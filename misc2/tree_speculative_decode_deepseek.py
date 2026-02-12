#!/usr/bin/env python3
"""
Tree Speculative Decoding: DeepSeek-V2-Lite (target) + DeepSeek-V2-Lite-AWQ (draft)

Key differences from linear speculative decoding:
  1. Draft model generates a TREE of candidates (top-k branching at each depth)
  2. Target model verifies ALL tree nodes in a SINGLE forward pass using tree attention mask
  3. Tree attention mask: each node can attend to its ancestors + prefix, but NOT siblings

4D mask convention for trust_remote_code DeepSeek-V2:
  1.0 = attend, 0.0 = masked (boolean-style)
  Model internally inverts and fills with -inf.

CRITICAL: mask dtype must match model's compute dtype!
  - AWQ (float16) → mask dtype = float16
  - BF16 target  → mask dtype = bfloat16

Usage:
  python tree_speculative_decode_deepseek.py \
      --target-model deepseek-ai/DeepSeek-V2-Lite \
      --draft-model TechxGenus/DeepSeek-V2-Lite-AWQ \
      --prompt "The future of artificial intelligence is" \
      --max-new-tokens 100 \
      --tree-width 3 \
      --tree-depth 4 \
      --max-draft-tokens 20 \
      --temperature 0.0 \
      --draft-temperature 0.2 \
      --mode generate \
      --verbose \
      --debug-inputs \
      --debug-routing --debug-routing-layers 1
"""
import argparse
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass, field
import numpy as np


# ============================================================================
# Debug Logger: captures forward inputs and MoE routing decisions
# ============================================================================

class DebugLogger:
    """
    Captures and prints debug info for draft/target model forward passes:
      - Input token IDs and their text
      - MoE routing results (which experts are selected per token) for specified layers

    Usage:
        logger = DebugLogger(tokenizer, log_inputs=True, log_routing=True, routing_layers=[1])
        logger.attach(model, "draft")  # registers hooks
        ...
        logger.set_step_info("draft_tree_expand", step=2)
        model(...)  # hooks fire, print debug info
        ...
        logger.detach()  # remove hooks
    """

    def __init__(
        self,
        tokenizer,
        log_inputs: bool = False,
        log_routing: bool = False,
        routing_layers: Optional[List[int]] = None,
    ):
        self.tokenizer = tokenizer
        self.log_inputs = log_inputs
        self.log_routing = log_routing
        self.routing_layers = routing_layers or [1]
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._input_hook = None
        self._step_label = ""
        self._step_num = 0
        self._model_label = ""
        self._enabled = True

    def set_step_info(self, label: str, step: int = 0):
        """Set context info for the next forward pass."""
        self._step_label = label
        self._step_num = step

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def attach(self, model, model_label: str):
        """Register hooks on the model."""
        self._model_label = model_label
        self.detach()

        # Hook on the embedding layer to capture input_ids
        if self.log_inputs:
            embed = None
            if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                embed = model.model.embed_tokens
            if embed is not None:
                h = embed.register_forward_hook(self._input_hook_fn)
                self._hooks.append(h)

        # Hook on MoE gate layers to capture routing
        if self.log_routing:
            for layer_idx in self.routing_layers:
                gate = self._find_moe_gate(model, layer_idx)
                if gate is not None:
                    h = gate.register_forward_hook(
                        lambda module, inp, out, li=layer_idx: self._routing_hook_fn(
                            module, inp, out, li
                        )
                    )
                    self._hooks.append(h)
                else:
                    print(f"[DebugLogger] WARNING: Could not find MoE gate "
                          f"for layer {layer_idx} in {model_label}")

    def detach(self):
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _find_moe_gate(self, model, layer_idx: int):
        """
        Find the MoE gate (router) Linear layer for a given decoder layer.
        DeepSeek-V2-Lite structure: model.layers[i].mlp.gate
        Layer 0 is dense (no gate), layer 1+ are MoE.
        """
        try:
            layer = model.model.layers[layer_idx]
            if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'gate'):
                return layer.mlp.gate
        except (AttributeError, IndexError):
            pass
        return None

    def _input_hook_fn(self, module, inp, out):
        if not self._enabled:
            return
        # inp[0] is the input_ids tensor to embed_tokens: [batch, seq_len]
        input_ids = inp[0]
        batch, seq_len = input_ids.shape
        ids = input_ids[0].tolist()
        tokens_str = [repr(self.tokenizer.decode([t])) for t in ids]

        print(f"\n{'─'*60}")
        print(f"[{self._model_label.upper()}] {self._step_label} "
              f"(step={self._step_num})")
        print(f"  Input IDs ({seq_len} tokens): {ids}")
        print(f"  Tokens: {tokens_str}")
        print(f"{'─'*60}")

    def _routing_hook_fn(self, module, inp, out, layer_idx: int):
        if not self._enabled:
            return
        # Gate input: hidden_states [batch*seq, hidden_dim] or [batch, seq, hidden_dim]
        # Gate output: router_logits [batch*seq, n_experts]
        # We need to compute topk ourselves since the gate only returns logits
        # For trust_remote_code DeepSeek-V2, the gate returns (topk_idx, topk_weight, aux_loss)
        # or just logits depending on implementation.

        # Handle different return formats
        if isinstance(out, tuple):
            # MoEGate returns (topk_idx, topk_weight, aux_loss)
            topk_idx = out[0]  # [num_tokens, num_experts_per_tok]
            topk_weight = out[1]  # [num_tokens, num_experts_per_tok]
        else:
            # Raw logits: [num_tokens, n_experts]
            logits = out
            scores = torch.softmax(logits.float(), dim=-1)
            topk_weight, topk_idx = torch.topk(scores, k=6, dim=-1)

        topk_idx_cpu = topk_idx.detach().cpu()
        topk_weight_cpu = topk_weight.detach().cpu().float()
        num_tokens = topk_idx_cpu.shape[0]

        print(f"\n  [Routing] Layer {layer_idx} — "
              f"{num_tokens} token(s), "
              f"top-{topk_idx_cpu.shape[1]} experts per token")
        # Print per-token routing (limit to first 16 tokens to avoid spam)
        show_n = min(num_tokens, 16)
        for t in range(show_n):
            experts = topk_idx_cpu[t].tolist()
            weights = [f"{w:.3f}" for w in topk_weight_cpu[t].tolist()]
            print(f"    token[{t}]: experts={experts}, weights=[{', '.join(weights)}]")
        if num_tokens > show_n:
            print(f"    ... ({num_tokens - show_n} more tokens omitted)")


# ============================================================================
# Tree Data Structures
# ============================================================================

@dataclass
class TreeNode:
    """A node in the draft token tree."""
    token_id: int
    log_prob: float
    cumulative_log_prob: float
    parent: Optional['TreeNode']
    depth: int
    node_id: int
    children: List['TreeNode'] = field(default_factory=list)


class DraftTree:
    """
    Manages growing a tree of draft tokens using a draft model.

    draft_temperature: temperature applied to logits BEFORE computing
        cumulative log-probs for tree pruning.
    """

    def __init__(self, top_k: int, device: torch.device, dtype: torch.dtype,
                 draft_temperature: float = 1.0):
        self.top_k = top_k
        self.device = device
        self.dtype = dtype
        self.draft_temperature = draft_temperature

        self.root = TreeNode(
            token_id=-1, log_prob=0.0, cumulative_log_prob=0.0,
            parent=None, depth=0, node_id=-1
        )
        self.active_leaves: List[TreeNode] = []
        self._node_counter = 0

        self._inference_mask = torch.eye(
            self.top_k, device=self.device, dtype=self.dtype
        )[None, None]

    def _sharpened_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.draft_temperature < 1e-8:
            indices = logits.argmax(dim=-1, keepdim=True)
            log_probs = torch.full_like(logits, float('-inf'))
            log_probs.scatter_(-1, indices, 0.0)
            return log_probs
        else:
            return F.log_softmax(logits / self.draft_temperature, dim=-1)

    def add_initial_level(self, logits: torch.Tensor):
        if logits.dim() == 2:
            logits = logits[0]
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k)

        for i in range(self.top_k):
            node = TreeNode(
                token_id=topk.indices[i].item(),
                log_prob=topk.values[i].item(),
                cumulative_log_prob=topk.values[i].item(),
                parent=self.root, depth=1,
                node_id=self._node_counter,
            )
            self.root.children.append(node)
            self._node_counter += 1
            self.active_leaves.append(node)

    def grow(self, logits: torch.Tensor):
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k, dim=-1)

        candidates = []
        for i, parent_leaf in enumerate(self.active_leaves):
            for j in range(self.top_k):
                child = TreeNode(
                    token_id=topk.indices[i, j].item(),
                    log_prob=topk.values[i, j].item(),
                    cumulative_log_prob=parent_leaf.cumulative_log_prob + topk.values[i, j].item(),
                    parent=parent_leaf,
                    depth=parent_leaf.depth + 1,
                    node_id=self._node_counter,
                )
                parent_leaf.children.append(child)
                self._node_counter += 1
                candidates.append(child)

        candidates.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        new_leaves = candidates[:self.top_k]

        parent_map = {id(leaf): i for i, leaf in enumerate(self.active_leaves)}
        parent_indices = torch.tensor(
            [parent_map[id(n.parent)] for n in new_leaves], device=self.device
        )

        inherited = self._inference_mask[:, :, parent_indices, :]
        self_attn = torch.eye(self.top_k, device=self.device, dtype=self.dtype)[None, None]
        self._inference_mask = torch.cat([inherited, self_attn], dim=3)

        self.active_leaves = new_leaves

    def get_draft_inference_inputs(self, past_kv_len: int):
        input_ids = torch.tensor(
            [[n.token_id for n in self.active_leaves]], device=self.device
        )
        depth = self.active_leaves[0].depth
        position_ids = torch.full_like(input_ids, past_kv_len + depth - 1)
        past_attend = torch.ones(
            1, 1, self.top_k, past_kv_len, dtype=self.dtype, device=self.device
        )
        attention_mask = torch.cat([past_attend, self._inference_mask], dim=3)
        return input_ids, attention_mask, position_ids

    def get_all_nodes_bfs(self) -> List[TreeNode]:
        result = []
        queue = list(self.root.children)
        while queue:
            node = queue.pop(0)
            result.append(node)
            queue.extend(node.children)
        return result

    def finalize(self, max_draft_tokens: int):
        all_nodes = self.get_all_nodes_bfs()
        all_nodes.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        draft_nodes = all_nodes[:max_draft_tokens]
        draft_nodes.sort(key=lambda n: n.node_id)

        N = len(draft_nodes)
        draft_token_ids = torch.tensor(
            [[n.token_id for n in draft_nodes]], device=self.device
        )
        tree_position_ids = torch.tensor(
            [n.depth - 1 for n in draft_nodes], device=self.device
        )

        node_id_to_idx = {n.node_id: i for i, n in enumerate(draft_nodes)}
        tree_mask = torch.eye(N, device=self.device, dtype=torch.bool)
        for i, node in enumerate(draft_nodes):
            curr = node.parent
            while curr is not None and curr.node_id in node_id_to_idx:
                parent_idx = node_id_to_idx[curr.node_id]
                tree_mask[i, parent_idx] = True
                curr = curr.parent

        tree_mask_float = tree_mask.to(self.dtype).unsqueeze(0).unsqueeze(0)

        draft_nodes_set = set(id(n) for n in draft_nodes)
        leaf_nodes = [
            n for n in draft_nodes
            if not any(id(c) in draft_nodes_set for c in n.children)
        ]
        max_depth = max(n.depth for n in draft_nodes) if draft_nodes else 0

        paths = []
        for leaf in leaf_nodes:
            path = []
            curr = leaf
            while curr.parent is not None and curr.node_id in node_id_to_idx:
                path.append(node_id_to_idx[curr.node_id])
                curr = curr.parent
            paths.append(list(reversed(path)))

        retrieve_indices = torch.full(
            (len(paths), max_depth), -1, dtype=torch.long, device=self.device
        )
        for i, path in enumerate(paths):
            retrieve_indices[i, :len(path)] = torch.tensor(
                path, dtype=torch.long, device=self.device
            )

        return draft_token_ids, tree_mask_float, tree_position_ids, retrieve_indices, draft_nodes


# ============================================================================
# 4D Boolean Mask Builders for DeepSeek-V2
# ============================================================================

def build_prefill_mask(seq_len: int, device, dtype):
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def build_decode_mask(kv_len: int, device, dtype):
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)


def build_tree_verify_mask(tree_mask_float, past_kv_len, device, dtype):
    N = tree_mask_float.shape[2]
    prefix_attend = torch.ones(1, 1, N, past_kv_len, dtype=dtype, device=device)
    tree_part = tree_mask_float.to(dtype=dtype, device=device)
    return torch.cat([prefix_attend, tree_part], dim=3)


# ============================================================================
# KV Cache Utilities
# ============================================================================

def clone_kv(pkv):
    if pkv is None:
        return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)


def kv_seq_len(pkv) -> int:
    if pkv is None or len(pkv) == 0:
        return 0
    return pkv[0][0].shape[2]


def trim_kv(pkv, new_len: int):
    if pkv is None:
        return None
    return tuple(tuple(t[:, :, :new_len, :] for t in layer) for layer in pkv)


def select_and_compact_kv(pkv, prefix_len: int, selected_indices: torch.Tensor):
    if pkv is None:
        return None
    result = []
    for layer in pkv:
        new_layer = []
        for t in layer:
            prefix = t[:, :, :prefix_len, :]
            tree_part = t[:, :, prefix_len:, :]
            idx = selected_indices.to(t.device)
            selected = tree_part[:, :, idx, :]
            new_layer.append(torch.cat([prefix, selected], dim=2))
        result.append(tuple(new_layer))
    return tuple(result)


def get_model_dtype(model):
    return next(model.parameters()).dtype


# ============================================================================
# Tree Speculative Decoder for DeepSeek-V2
# ============================================================================

class TreeSpeculativeDecoderDeepSeek:

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        tree_width: int = 3,
        tree_depth: int = 4,
        max_draft_tokens: int = 20,
        temperature: float = 0.0,
        draft_temperature: Optional[float] = None,
        target_device=None,
        draft_device=None,
        debug_logger: Optional[DebugLogger] = None,
    ):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.tree_width = tree_width
        self.tree_depth = tree_depth
        self.max_draft_tokens = max_draft_tokens
        self.temp = temperature
        self.debug = debug_logger

        if draft_temperature is not None:
            self.draft_temp = draft_temperature
        elif temperature < 1e-8:
            self.draft_temp = 0.2
        else:
            self.draft_temp = 1.0

        self.t_dev = target_device or next(target_model.parameters()).device
        self.d_dev = draft_device or next(draft_model.parameters()).device
        self.t_dtype = get_model_dtype(target_model)
        self.d_dtype = get_model_dtype(draft_model)

    # ---------- Model Forward Helpers ----------

    @torch.no_grad()
    def _prefill(self, model, input_ids, device, dtype):
        seq_len = input_ids.shape[1]
        mask = build_prefill_mask(seq_len, device, dtype)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        out = model(
            input_ids=input_ids.to(device), attention_mask=mask,
            position_ids=pos, use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _decode_one(self, model, token_id, past, abs_pos, device, dtype):
        inp = torch.tensor([[token_id]], device=device)
        pk = kv_seq_len(past)
        mask = build_decode_mask(pk + 1, device, dtype)
        pid = torch.tensor([[abs_pos]], device=device)
        out = model(
            input_ids=inp, attention_mask=mask, position_ids=pid,
            past_key_values=past, use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _draft_tree_expand(self, model, input_ids, attention_mask, position_ids, past, device):
        out = model(
            input_ids=input_ids.to(device), attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past,
            use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _target_verify_tree(self, model, draft_token_ids, tree_mask, tree_pos_ids,
                            past, prefix_abs_pos, device, dtype):
        pk = kv_seq_len(past)
        full_mask = build_tree_verify_mask(tree_mask, pk, device, dtype)
        pos_ids = (tree_pos_ids + prefix_abs_pos).unsqueeze(0).to(device)
        out = model(
            input_ids=draft_token_ids.to(device), attention_mask=full_mask,
            position_ids=pos_ids, past_key_values=past,
            use_cache=True, return_dict=True,
        )
        return out.logits, out.past_key_values

    # ---------- Tree Draft Generation ----------

    @torch.no_grad()
    def _build_draft_tree(self, draft_past, last_logits, prefix_len):
        draft_past_snapshot = clone_kv(draft_past)

        tree = DraftTree(
            top_k=self.tree_width, device=self.d_dev,
            dtype=self.d_dtype, draft_temperature=self.draft_temp,
        )

        if last_logits.dim() == 3:
            last_logits = last_logits[0, -1]
        elif last_logits.dim() == 2:
            last_logits = last_logits[0]

        tree.add_initial_level(last_logits)

        current_past = draft_past
        past_kv_base = kv_seq_len(draft_past)

        for depth_step in range(self.tree_depth - 1):
            input_ids, attn_mask, pos_ids = tree.get_draft_inference_inputs(past_kv_base)

            if self.debug:
                self.debug.set_step_info("draft_tree_expand", step=depth_step + 1)

            logits, current_past = self._draft_tree_expand(
                self.draft, input_ids, attn_mask, pos_ids,
                current_past, self.d_dev
            )
            tree.grow(logits[0])

        return tree, draft_past_snapshot

    # ---------- Verification & Acceptance ----------

    @torch.no_grad()
    def _verify_and_accept(self, tree, target_past, target_last_logits, prefix_abs_pos):
        (draft_token_ids, tree_mask_float, tree_pos_ids,
         retrieve_indices, draft_nodes) = tree.finalize(self.max_draft_tokens)

        N = len(draft_nodes)

        if N == 0:
            if target_last_logits.dim() == 3:
                target_last_logits = target_last_logits[0, -1]
            elif target_last_logits.dim() == 2:
                target_last_logits = target_last_logits[0]
            tok = target_last_logits.argmax().item()
            return [tok], [prefix_abs_pos], 0, 0, 0, target_past

        target_past_snapshot = clone_kv(target_past)

        if self.debug:
            self.debug.set_step_info("target_verify_tree", step=0)

        verify_logits, verify_past = self._target_verify_tree(
            self.target, draft_token_ids, tree_mask_float, tree_pos_ids,
            target_past, prefix_abs_pos, self.t_dev, self.t_dtype,
        )

        if target_last_logits.dim() == 3:
            target_last_logits = target_last_logits[0, -1]
        elif target_last_logits.dim() == 2:
            target_last_logits = target_last_logits[0]

        target_prefix_token = target_last_logits.argmax().item()

        best_path_idx = 0
        best_accept_len = 0
        best_bonus_token = target_prefix_token
        best_path_total_len = 0

        num_paths = retrieve_indices.shape[0]

        for p in range(num_paths):
            path = retrieve_indices[p]
            valid_path = path[path >= 0].tolist()
            if len(valid_path) == 0:
                continue

            accept_count = 0
            for step, node_idx in enumerate(valid_path):
                draft_tok = draft_nodes[node_idx].token_id
                if step == 0:
                    target_tok = target_prefix_token
                else:
                    prev_idx = valid_path[step - 1]
                    target_tok = verify_logits[0, prev_idx].argmax().item()

                if draft_tok == target_tok:
                    accept_count += 1
                else:
                    break

            if accept_count > best_accept_len:
                best_accept_len = accept_count
                best_path_idx = p
                best_path_total_len = len(valid_path)
                if accept_count > 0 and accept_count == len(valid_path):
                    last_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_idx].argmax().item()
                elif accept_count > 0:
                    last_accepted_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_accepted_idx].argmax().item()
                else:
                    best_bonus_token = target_prefix_token

        if best_accept_len == 0 and num_paths > 0:
            for p in range(num_paths):
                path = retrieve_indices[p]
                valid_path = path[path >= 0].tolist()
                if len(valid_path) > best_path_total_len:
                    best_path_total_len = len(valid_path)

        best_path = retrieve_indices[best_path_idx]
        valid_best_path = best_path[best_path >= 0].tolist()

        accepted_tokens = []
        accepted_node_indices = []
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_tokens.append(draft_nodes[node_idx].token_id)
            accepted_node_indices.append(node_idx)
        accepted_tokens.append(best_bonus_token)

        accepted_positions = []
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_positions.append(prefix_abs_pos + draft_nodes[node_idx].depth - 1)
        if best_accept_len > 0:
            last_node = draft_nodes[valid_best_path[best_accept_len - 1]]
            accepted_positions.append(prefix_abs_pos + last_node.depth)
        else:
            accepted_positions.append(prefix_abs_pos)

        if best_accept_len > 0:
            selected = torch.tensor(accepted_node_indices, device=self.t_dev)
            new_target_past = select_and_compact_kv(
                verify_past, kv_seq_len(target_past_snapshot), selected
            )
        else:
            new_target_past = target_past_snapshot

        return (
            accepted_tokens, accepted_positions,
            best_accept_len, N, best_path_total_len, new_target_past,
        )

    # ---------- Main Generate Loop ----------

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=100, eos_token_id=None, verbose=False):
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]

        # Attach debug loggers
        if self.debug:
            self.debug.attach(self.draft, "draft")
        # Create a separate logger for target if same model is used for both
        self._target_debug = None
        if self.debug and self.debug.log_routing:
            # For target, we create a separate set of hooks
            self._target_debug = DebugLogger(
                self.tok,
                log_inputs=self.debug.log_inputs,
                log_routing=self.debug.log_routing,
                routing_layers=self.debug.routing_layers,
            )
            self._target_debug.attach(self.target, "target")
            self._target_debug.disable()  # only enable during verify

        # Prefill — disable debug for prefill (too noisy)
        if self.debug:
            self.debug.disable()
        if self._target_debug:
            self._target_debug.disable()

        d_logits, d_past = self._prefill(self.draft, input_ids, self.d_dev, self.d_dtype)
        t_logits, t_past = self._prefill(self.target, input_ids, self.t_dev, self.t_dtype)

        if self.debug:
            self.debug.enable()
        if self._target_debug:
            self._target_debug.enable()

        d_last_logits = d_logits[:, -1:, :]
        t_last_logits = t_logits[:, -1:, :]

        tokens = input_ids[0].tolist()
        tot_acc = tot_prop = tot_gen = steps = 0
        tot_path_acc = tot_path_len = 0
        t0 = time.time()

        while tot_gen < max_new_tokens:
            current_abs_pos = plen + tot_gen

            # 1. Build draft tree
            tree, d_past_snapshot = self._build_draft_tree(
                d_past, d_last_logits, current_abs_pos
            )

            # 2. Verify with target
            if self._target_debug:
                self._target_debug.enable()

            (accepted, accepted_pos, n_acc, n_prop, best_path_len,
             new_t_past) = self._verify_and_accept(
                tree, t_past, t_last_logits, current_abs_pos
            )

            if self._target_debug:
                self._target_debug.disable()

            t_past = new_t_past
            tot_acc += n_acc
            tot_prop += n_prop
            tot_path_acc += n_acc
            tot_path_len += best_path_len

            eos_found = False
            final_accepted = []
            for tk in accepted:
                final_accepted.append(tk)
                if eos_token_id is not None and tk == eos_token_id:
                    eos_found = True
                    break

            tokens.extend(final_accepted)
            tot_gen += len(final_accepted)
            steps += 1

            if eos_found:
                break

            # 3. Rebuild KV caches — disable debug for rebuild
            if self.debug:
                self.debug.disable()
            if self._target_debug:
                self._target_debug.disable()

            rebuild_ids = torch.tensor([final_accepted], device=self.t_dev)
            rebuild_n = len(final_accepted)

            t_pk = kv_seq_len(new_t_past)
            if rebuild_n == 1:
                t_mask = build_decode_mask(t_pk + 1, self.t_dev, self.t_dtype)
                t_pid = torch.tensor([[current_abs_pos]], device=self.t_dev)
            else:
                t_mask = torch.ones(
                    1, 1, rebuild_n, t_pk + rebuild_n,
                    dtype=self.t_dtype, device=self.t_dev
                )
                for i in range(rebuild_n):
                    for j in range(i + 1, rebuild_n):
                        t_mask[0, 0, i, t_pk + j] = 0.0
                t_pid = torch.arange(
                    current_abs_pos, current_abs_pos + rebuild_n,
                    device=self.t_dev
                ).unsqueeze(0)

            t_out = self.target(
                input_ids=rebuild_ids, attention_mask=t_mask,
                position_ids=t_pid, past_key_values=new_t_past,
                use_cache=True, return_dict=True,
            )
            t_past = t_out.past_key_values
            t_last_logits = t_out.logits[:, -1:, :]

            d_rebuild_ids = torch.tensor([final_accepted], device=self.d_dev)
            d_pk = kv_seq_len(d_past_snapshot)
            if rebuild_n == 1:
                d_mask = build_decode_mask(d_pk + 1, self.d_dev, self.d_dtype)
                d_pid = torch.tensor([[current_abs_pos]], device=self.d_dev)
            else:
                d_mask = torch.ones(
                    1, 1, rebuild_n, d_pk + rebuild_n,
                    dtype=self.d_dtype, device=self.d_dev
                )
                for i in range(rebuild_n):
                    for j in range(i + 1, rebuild_n):
                        d_mask[0, 0, i, d_pk + j] = 0.0
                d_pid = torch.arange(
                    current_abs_pos, current_abs_pos + rebuild_n,
                    device=self.d_dev
                ).unsqueeze(0)

            d_out = self.draft(
                input_ids=d_rebuild_ids, attention_mask=d_mask,
                position_ids=d_pid, past_key_values=d_past_snapshot,
                use_cache=True, return_dict=True,
            )
            d_past = d_out.past_key_values
            d_last_logits = d_out.logits[:, -1:, :]

            # Re-enable debug for next iteration
            if self.debug:
                self.debug.enable()

            if verbose and steps % 2 == 0:
                tree_util = tot_acc / max(tot_prop, 1)
                path_rate = tot_path_acc / max(tot_path_len, 1)
                avg_per_step = tot_gen / max(steps, 1)
                speed = tot_gen / (time.time() - t0 + 1e-6)
                print(
                    f"Step {steps}: "
                    f"path_accept={n_acc}/{best_path_len}, "
                    f"tree_util={tree_util:.1%}, "
                    f"path_rate={path_rate:.1%}, "
                    f"avg_tok/step={avg_per_step:.1f}, "
                    f"speed={speed:.1f} tok/s"
                )

        # Cleanup hooks
        if self.debug:
            self.debug.detach()
        if self._target_debug:
            self._target_debug.detach()

        if tot_gen > max_new_tokens:
            tot_gen = max_new_tokens

        gen = tokens[plen:plen + tot_gen]
        text = self.tok.decode(gen, skip_special_tokens=True)
        dt = time.time() - t0

        return text, {
            "tree_utilization": tot_acc / max(tot_prop, 1),
            "path_accept_rate": tot_path_acc / max(tot_path_len, 1),
            "avg_accepted_per_step": tot_acc / max(steps, 1),
            "avg_tokens_per_step": tot_gen / max(steps, 1),
            "total_generated_tokens": tot_gen,
            "steps": steps,
            "time_seconds": dt,
            "tokens_per_second": tot_gen / max(dt, 1e-6),
            "token_ids": torch.tensor(gen),
            "tree_width": self.tree_width,
            "tree_depth": self.tree_depth,
            "max_draft_tokens": self.max_draft_tokens,
            "temperature": self.temp,
            "draft_temperature": self.draft_temp,
        }


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Tree Speculative Decoding with DeepSeek-V2-Lite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model arguments
    parser.add_argument("--target-model", type=str,
                        default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--draft-model", type=str,
                        default="TechxGenus/DeepSeek-V2-Lite-AWQ")
    parser.add_argument("--target-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--draft-dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"])

    # Generation arguments
    parser.add_argument("--prompt", type=str,
                        default="The future of artificial intelligence is")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)

    # Tree speculative decoding arguments
    parser.add_argument("--tree-width", type=int, default=3)
    parser.add_argument("--tree-depth", type=int, default=4)
    parser.add_argument("--max-draft-tokens", type=int, default=20)
    parser.add_argument("--draft-temperature", type=float, default=None)

    # Debug arguments
    parser.add_argument("--debug-inputs", action="store_true",
                        help="Print input token IDs for every draft/target forward pass")
    parser.add_argument("--debug-routing", action="store_true",
                        help="Print MoE routing results (expert selection) per token")
    parser.add_argument("--debug-routing-layers", type=int, nargs="+", default=[1],
                        help="Which layer indices to capture MoE routing from. "
                             "Layer 0 is dense in DeepSeek-V2-Lite, layer 1+ are MoE. "
                             "Example: --debug-routing-layers 1 3 5")

    # Run mode
    parser.add_argument("--mode", type=str, default="generate",
                        choices=["generate", "test", "benchmark"])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def load_models(args):
    t_dtype = resolve_dtype(args.target_dtype)
    d_dtype = resolve_dtype(args.draft_dtype)

    print(f"Loading target model: {args.target_model} ({args.target_dtype})")
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, trust_remote_code=True,
        torch_dtype=t_dtype, device_map="auto",
        attn_implementation="eager",
    ).eval()
    t_dev = next(target_model.parameters()).device
    print(f"  Target on: {t_dev}, dtype: {t_dtype}")

    print(f"Loading draft model:  {args.draft_model} ({args.draft_dtype})")
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, trust_remote_code=True,
        torch_dtype=d_dtype, device_map="auto",
    ).eval()
    d_dev = next(draft_model.parameters()).device
    print(f"  Draft on: {d_dev}, dtype: {d_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return target_model, draft_model, tokenizer, t_dev, d_dev


def make_debug_logger(args, tokenizer) -> Optional[DebugLogger]:
    if not args.debug_inputs and not args.debug_routing:
        return None
    return DebugLogger(
        tokenizer=tokenizer,
        log_inputs=args.debug_inputs,
        log_routing=args.debug_routing,
        routing_layers=args.debug_routing_layers,
    )


def make_decoder(args, target_model, draft_model, tokenizer, t_dev, d_dev,
                 debug_logger=None):
    return TreeSpeculativeDecoderDeepSeek(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=args.tree_width,
        tree_depth=args.tree_depth,
        max_draft_tokens=args.max_draft_tokens,
        temperature=args.temperature,
        draft_temperature=args.draft_temperature,
        target_device=t_dev,
        draft_device=d_dev,
        debug_logger=debug_logger,
    )


def print_stats(stats, prompt):
    print(f"\n{'='*70}")
    print("GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"Prompt:             {prompt}")

    text = stats.get('_text', '')
    print(f"Output:             {text[:300]}...")

    print(f"Temperature:        {stats['temperature']}")
    draft_temp_str = f"{stats['draft_temperature']}"
    if stats['temperature'] < 1e-8 and abs(stats['draft_temperature'] - 0.2) < 1e-8:
        draft_temp_str += "  (auto: greedy sharpening)"
    print(f"Draft temperature:  {draft_temp_str}")
    print(f"Tree config:        width={stats['tree_width']}, "
          f"depth={stats['tree_depth']}, "
          f"max_draft={stats['max_draft_tokens']}")
    print(f"Tokens generated:   {stats['total_generated_tokens']}")
    print(f"Decode steps:       {stats['steps']}")
    print(f"Tree utilization:   {stats['tree_utilization']:.1%}")
    print(f"Path accept rate:   {stats['path_accept_rate']:.1%}")
    print(f"Avg accepted/step:  {stats['avg_accepted_per_step']:.1f}")
    print(f"Avg tokens/step:    {stats['avg_tokens_per_step']:.1f}")
    print(f"Tokens/sec:         {stats['tokens_per_second']:.2f}")
    print(f"Wall time:          {stats['time_seconds']:.2f}s")
    print(f"{'='*70}")


def run_generate(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    debug_logger = make_debug_logger(args, tokenizer)
    decoder = make_decoder(args, target_model, draft_model, tokenizer,
                           t_dev, d_dev, debug_logger)

    text, stats = decoder.generate(
        args.prompt, max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id, verbose=args.verbose,
    )
    stats['_text'] = text
    print_stats(stats, args.prompt)
    return text, stats


def run_test(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    d_dtype = get_model_dtype(draft_model)

    print(f"\n{'='*70}")
    print("TEST: Self-speculative (draft=target=draft_model, temp=0)")
    print(f"{'='*70}")

    plen = tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[1]

    torch.manual_seed(args.seed)
    inp_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"].to(d_dev)
    with torch.no_grad():
        gen = inp_ids.clone()
        m_pf = build_prefill_mask(plen, d_dev, d_dtype)
        p_pf = torch.arange(plen, device=d_dev).unsqueeze(0)
        o = draft_model(
            input_ids=gen, attention_mask=m_pf,
            position_ids=p_pf, use_cache=True, return_dict=True
        )
        cache_g = o.past_key_values
        logits_g = o.logits[:, -1, :]

        n_ref = 30
        for step in range(n_ref):
            nt = logits_g.argmax(dim=-1, keepdim=True)
            gen = torch.cat([gen, nt], dim=1)
            pk = kv_seq_len(cache_g)
            m = build_decode_mask(pk + 1, d_dev, d_dtype)
            p = torch.tensor([[pk]], device=d_dev)
            o = draft_model(
                input_ids=nt, attention_mask=m,
                position_ids=p, past_key_values=cache_g,
                use_cache=True, return_dict=True
            )
            cache_g = o.past_key_values
            logits_g = o.logits[:, -1, :]

    std_ids = gen[0, plen:plen + n_ref].cpu()
    print(f"Greedy reference (first 10): {std_ids[:10].tolist()}")
    print(f"Text: {tokenizer.decode(std_ids, skip_special_tokens=True)}")

    torch.manual_seed(args.seed)
    debug_logger = make_debug_logger(args, tokenizer)
    tree_spec_self = TreeSpeculativeDecoderDeepSeek(
        target_model=draft_model, draft_model=draft_model,
        tokenizer=tokenizer, tree_width=args.tree_width,
        tree_depth=args.tree_depth, max_draft_tokens=args.max_draft_tokens,
        temperature=0.0, draft_temperature=0.2,
        target_device=d_dev, draft_device=d_dev,
        debug_logger=debug_logger,
    )
    _, stats_self = tree_spec_self.generate(
        args.prompt, max_new_tokens=n_ref, eos_token_id=None, verbose=args.verbose
    )
    spec_ids = stats_self["token_ids"][:n_ref]

    print(f"\nTree Spec IDs (first 10): {spec_ids[:10].tolist()}")
    print(f"Greedy    IDs (first 10): {std_ids[:10].tolist()}")
    print(f"Tree utilization:  {stats_self['tree_utilization']:.1%}")
    print(f"Path accept rate:  {stats_self['path_accept_rate']:.1%}")
    print(f"Avg tokens/step:   {stats_self['avg_tokens_per_step']:.1f}")
    print(f"Draft temperature: {stats_self['draft_temperature']}")

    if torch.equal(spec_ids, std_ids):
        print(f"\n✅✅✅ TEST PASSED ✅✅✅")
    else:
        print(f"\n❌ TEST FAILED")
        for i in range(min(len(spec_ids), len(std_ids))):
            if spec_ids[i] != std_ids[i]:
                print(f"  First diff at pos {i}: "
                      f"spec={spec_ids[i].item()}, std={std_ids[i].item()}")
                break


def run_benchmark(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    plen = tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[1]

    print(f"\n{'='*70}")
    print(f"BENCHMARK: {args.max_new_tokens} tokens, temperature={args.temperature}")
    print(f"{'='*70}")

    print(f"\n[1] Standard autoregressive...")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    gen_kwargs = {"max_new_tokens": args.max_new_tokens,
                  "pad_token_id": tokenizer.eos_token_id}
    if args.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = args.temperature
    else:
        gen_kwargs["do_sample"] = False
    std_out = target_model.generate(
        **tokenizer(args.prompt, return_tensors="pt").to(t_dev), **gen_kwargs,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    std_time = time.time() - t0
    std_gen = std_out.shape[1] - plen

    print(f"[2] Tree Speculative...")
    torch.manual_seed(args.seed)
    # No debug for benchmark
    decoder = make_decoder(args, target_model, draft_model, tokenizer,
                           t_dev, d_dev, debug_logger=None)
    _, st = decoder.generate(
        args.prompt, max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id, verbose=args.verbose
    )

    hdr = (f"{'Method':<45} {'Time':>7} {'Tok/s':>7} "
           f"{'TreeUtil':>8} {'PathRate':>8} {'Tok/Step':>8} {'Steps':>6}")
    print(f"\n{hdr}")
    print("-" * len(hdr))
    print(f"{'Standard autoregressive':<45} "
          f"{std_time:>6.2f}s {std_gen / std_time:>6.1f} "
          f"{'—':>8} {'—':>8} {'1.0':>8} {std_gen:>6}")
    print(f"{'Tree Spec (draft + target)':<45} "
          f"{st['time_seconds']:>6.2f}s "
          f"{st['tokens_per_second']:>6.1f} "
          f"{st['tree_utilization']:>7.1%} "
          f"{st['path_accept_rate']:>7.1%} "
          f"{st['avg_tokens_per_step']:>7.1f} "
          f"{st['steps']:>6}")

    sp = std_time / st['time_seconds']
    print(f"\n  → {'✅ Speedup' if sp > 1 else '⚠️  Slowdown'}: {sp:.2f}x")
    print(f"{'='*70}")


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.empty_cache()

    target_model, draft_model, tokenizer, t_dev, d_dev = load_models(args)

    if args.mode == "generate":
        run_generate(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    elif args.mode == "test":
        run_test(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    elif args.mode == "benchmark":
        run_benchmark(args, target_model, draft_model, tokenizer, t_dev, d_dev)


if __name__ == "__main__":
    main()