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
      --verbose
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
    node_id: int  # unique creation-order ID
    children: List['TreeNode'] = field(default_factory=list)


class DraftTree:
    """
    Manages growing a tree of draft tokens using a draft model.

    The tree grows level by level:
      - Level 0: top-k tokens from the last logits
      - Level d: for each active leaf, get top-k children, then prune
                 to keep only the global top-k by cumulative log-prob

    This keeps exactly `top_k` active leaves at each depth level,
    enabling efficient batched inference on the draft model.

    draft_temperature: temperature applied to logits BEFORE computing
        cumulative log-probs for tree pruning. Lower values sharpen the
        distribution, preventing less-probable initial tokens from
        accumulating erroneously high cumulative scores at deeper levels.
        Paper recommends 0.2 for greedy (target temp=0) decoding.
    """

    def __init__(self, top_k: int, device: torch.device, dtype: torch.dtype,
                 draft_temperature: float = 1.0):
        self.top_k = top_k
        self.device = device
        self.dtype = dtype
        self.draft_temperature = draft_temperature

        # Virtual root (not a real token)
        self.root = TreeNode(
            token_id=-1, log_prob=0.0, cumulative_log_prob=0.0,
            parent=None, depth=0, node_id=-1
        )
        self.active_leaves: List[TreeNode] = []
        self._node_counter = 0

        # Incremental mask for draft model inference
        # Shape: [1, 1, top_k, growing_kv_dim]
        # Convention: 1.0 = attend, 0.0 = masked
        self._inference_mask = torch.eye(
            self.top_k, device=self.device, dtype=self.dtype
        )[None, None]  # [1, 1, k, k]

    def _sharpened_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute log-probabilities with draft temperature sharpening.

        When draft_temperature < 1.0, the distribution becomes more peaked,
        so top-1 tokens get even higher log-prob and lower-ranked tokens
        get much lower log-prob. This prevents cumulative probability
        divergence at deeper tree levels.
        """
        if self.draft_temperature < 1e-8:
            # Pure greedy: one-hot log-probs
            indices = logits.argmax(dim=-1, keepdim=True)
            log_probs = torch.full_like(logits, float('-inf'))
            log_probs.scatter_(-1, indices, 0.0)
            return log_probs
        else:
            return F.log_softmax(logits / self.draft_temperature, dim=-1)

    def add_initial_level(self, logits: torch.Tensor):
        """
        Create the first level of the tree from the last logits.
        logits: [vocab_size] or [1, vocab_size]
        """
        if logits.dim() == 2:
            logits = logits[0]
        log_probs = self._sharpened_log_probs(logits)
        topk = torch.topk(log_probs, self.top_k)

        for i in range(self.top_k):
            node = TreeNode(
                token_id=topk.indices[i].item(),
                log_prob=topk.values[i].item(),
                cumulative_log_prob=topk.values[i].item(),
                parent=self.root,
                depth=1,
                node_id=self._node_counter,
            )
            self.root.children.append(node)
            self._node_counter += 1
            self.active_leaves.append(node)

    def grow(self, logits: torch.Tensor):
        """
        Expand the tree by one level.
        logits: [top_k, vocab_size] — one row per active leaf
        """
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

        # Prune: keep only global top-k by cumulative log prob
        candidates.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        new_leaves = candidates[:self.top_k]

        # Update incremental attention mask
        parent_map = {id(leaf): i for i, leaf in enumerate(self.active_leaves)}
        parent_indices = torch.tensor(
            [parent_map[id(n.parent)] for n in new_leaves],
            device=self.device
        )

        inherited = self._inference_mask[:, :, parent_indices, :]
        self_attn = torch.eye(self.top_k, device=self.device, dtype=self.dtype)[None, None]
        self._inference_mask = torch.cat([inherited, self_attn], dim=3)

        self.active_leaves = new_leaves

    def get_draft_inference_inputs(self, past_kv_len: int):
        """
        Get inputs for the draft model's next tree-expansion step.

        Returns:
            input_ids: [1, top_k]
            attention_mask: [1, 1, top_k, past_kv_len + tree_kv_len]  (1.0/0.0 convention)
            position_ids: [1, top_k]
        """
        input_ids = torch.tensor(
            [[n.token_id for n in self.active_leaves]],
            device=self.device
        )

        depth = self.active_leaves[0].depth
        position_ids = torch.full_like(input_ids, past_kv_len + depth - 1)

        past_attend = torch.ones(
            1, 1, self.top_k, past_kv_len,
            dtype=self.dtype, device=self.device
        )
        attention_mask = torch.cat([past_attend, self._inference_mask], dim=3)

        return input_ids, attention_mask, position_ids

    def get_all_nodes_bfs(self) -> List[TreeNode]:
        """Get all real (non-root) nodes in BFS order."""
        result = []
        queue = list(self.root.children)
        while queue:
            node = queue.pop(0)
            result.append(node)
            queue.extend(node.children)
        return result

    def finalize(self, max_draft_tokens: int):
        """
        Select the best `max_draft_tokens` nodes and produce verification inputs.

        Returns:
            draft_token_ids: [1, N]  — the draft tokens
            tree_mask: [1, 1, N, N]  — tree attention mask (1.0/0.0)
            tree_position_ids: [N]   — position offset for each node
            retrieve_indices: [num_paths, max_depth] — for extracting candidate paths
            draft_nodes: List[TreeNode] — the selected nodes
        """
        all_nodes = self.get_all_nodes_bfs()

        all_nodes.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        draft_nodes = all_nodes[:max_draft_tokens]

        draft_nodes.sort(key=lambda n: n.node_id)

        N = len(draft_nodes)

        draft_token_ids = torch.tensor(
            [[n.token_id for n in draft_nodes]],
            device=self.device
        )

        tree_position_ids = torch.tensor(
            [n.depth - 1 for n in draft_nodes],
            device=self.device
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
            (len(paths), max_depth), -1,
            dtype=torch.long, device=self.device
        )
        for i, path in enumerate(paths):
            retrieve_indices[i, :len(path)] = torch.tensor(
                path, dtype=torch.long, device=self.device
            )

        return draft_token_ids, tree_mask_float, tree_position_ids, retrieve_indices, draft_nodes


# ============================================================================
# 4D Boolean Mask Builders for DeepSeek-V2
# Convention: 1.0 = attend, 0.0 = masked
# ============================================================================

def build_prefill_mask(seq_len: int, device, dtype):
    """Lower-triangular causal mask for prefill."""
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def build_decode_mask(kv_len: int, device, dtype):
    """All-ones mask for single-token decode (attend to everything)."""
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)


def build_tree_verify_mask(
    tree_mask_float: torch.Tensor,
    past_kv_len: int,
    device, dtype
) -> torch.Tensor:
    """
    Build 4D attention mask for tree verification on the target model.

    Layout:
        - Left block [N, past_kv_len]: all 1.0 (attend to entire prefix)
        - Right block [N, N]: the tree mask (ancestor relationship)

    Result shape: [1, 1, N, past_kv_len + N]
    """
    N = tree_mask_float.shape[2]

    prefix_attend = torch.ones(
        1, 1, N, past_kv_len,
        dtype=dtype, device=device
    )

    tree_part = tree_mask_float.to(dtype=dtype, device=device)

    return torch.cat([prefix_attend, tree_part], dim=3)


# ============================================================================
# KV Cache Utilities
# ============================================================================

def clone_kv(pkv):
    """Deep-clone a tuple-of-tuples KV cache."""
    if pkv is None:
        return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)


def kv_seq_len(pkv) -> int:
    """Get the sequence length stored in a KV cache."""
    if pkv is None or len(pkv) == 0:
        return 0
    return pkv[0][0].shape[2]


def trim_kv(pkv, new_len: int):
    """Trim KV cache to `new_len` along the sequence dimension."""
    if pkv is None:
        return None
    return tuple(
        tuple(t[:, :, :new_len, :] for t in layer)
        for layer in pkv
    )


def select_and_compact_kv(pkv, prefix_len: int, selected_indices: torch.Tensor):
    """
    Keep prefix [:prefix_len] and reorder selected tree entries.
    """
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
    """Get the compute dtype of the model."""
    return next(model.parameters()).dtype


# ============================================================================
# Tree Speculative Decoder for DeepSeek-V2
# ============================================================================

class TreeSpeculativeDecoderDeepSeek:
    """
    Tree Speculative Decoding with DeepSeek-V2-Lite.

    Algorithm:
    1. DRAFT: Build a tree of candidate tokens using the draft model
    2. VERIFY: Feed ALL tree nodes to target model in ONE forward pass
    3. ACCEPT: Find the longest accepted path using greedy matching
    4. REBUILD: Update both models' KV caches with accepted tokens
    """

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
    ):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.tree_width = tree_width
        self.tree_depth = tree_depth
        self.max_draft_tokens = max_draft_tokens
        self.temp = temperature

        # Draft sharpening temperature:
        #   - Explicit override if provided
        #   - Auto: 0.2 for greedy target, 1.0 otherwise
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
        """Prefill with causal mask."""
        seq_len = input_ids.shape[1]
        mask = build_prefill_mask(seq_len, device, dtype)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        out = model(
            input_ids=input_ids.to(device),
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _decode_one(self, model, token_id, past, abs_pos, device, dtype):
        """Single-token decode step."""
        inp = torch.tensor([[token_id]], device=device)
        pk = kv_seq_len(past)
        mask = build_decode_mask(pk + 1, device, dtype)
        pid = torch.tensor([[abs_pos]], device=device)
        out = model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pid,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _draft_tree_expand(self, model, input_ids, attention_mask, position_ids, past, device):
        """
        Forward pass for tree expansion on draft model.
        """
        out = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        return out.logits, out.past_key_values

    @torch.no_grad()
    def _target_verify_tree(self, model, draft_token_ids, tree_mask, tree_pos_ids,
                            past, prefix_abs_pos, device, dtype):
        """
        Verify all tree nodes in one target model forward pass.
        """
        pk = kv_seq_len(past)
        N = draft_token_ids.shape[1]

        full_mask = build_tree_verify_mask(tree_mask, pk, device, dtype)
        pos_ids = (tree_pos_ids + prefix_abs_pos).unsqueeze(0).to(device)

        out = model(
            input_ids=draft_token_ids.to(device),
            attention_mask=full_mask,
            position_ids=pos_ids,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        return out.logits, out.past_key_values

    # ---------- Tree Draft Generation ----------

    @torch.no_grad()
    def _build_draft_tree(self, draft_past, last_logits, prefix_len):
        """
        Build the draft tree using the draft model.
        """
        draft_past_snapshot = clone_kv(draft_past)

        tree = DraftTree(
            top_k=self.tree_width,
            device=self.d_dev,
            dtype=self.d_dtype,
            draft_temperature=self.draft_temp,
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

            logits, current_past = self._draft_tree_expand(
                self.draft, input_ids, attn_mask, pos_ids,
                current_past, self.d_dev
            )

            tree.grow(logits[0])

        return tree, draft_past_snapshot

    # ---------- Verification & Acceptance ----------

    @torch.no_grad()
    def _verify_and_accept(
        self,
        tree: DraftTree,
        target_past,
        target_last_logits,
        prefix_abs_pos: int,
    ):
        """
        Verify the draft tree with the target model and find the best accepted path.

        Returns:
            accepted_tokens: list of accepted token IDs
            accepted_positions: list of absolute positions for accepted tokens
            n_accepted: number of tokens accepted from the draft (excluding bonus)
            n_proposed: total number of draft tree nodes
            best_path_len: length of the best candidate path (for path accept rate)
            new_target_past: updated target KV cache
        """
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

        verify_logits, verify_past = self._target_verify_tree(
            self.target,
            draft_token_ids,
            tree_mask_float,
            tree_pos_ids,
            target_past,
            prefix_abs_pos,
            self.t_dev,
            self.t_dtype,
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

        # If no path had any accepts, record the longest path for denominator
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
                verify_past,
                kv_seq_len(target_past_snapshot),
                selected
            )
        else:
            new_target_past = target_past_snapshot

        return (
            accepted_tokens,
            accepted_positions,
            best_accept_len,
            N,
            best_path_total_len,
            new_target_past,
        )

    # ---------- Main Generate Loop ----------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        eos_token_id: Optional[int] = None,
        verbose: bool = False,
    ):
        """
        Generate text using tree speculative decoding.
        """
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]

        # Prefill both models
        d_logits, d_past = self._prefill(
            self.draft, input_ids, self.d_dev, self.d_dtype)
        t_logits, t_past = self._prefill(
            self.target, input_ids, self.t_dev, self.t_dtype)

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

            # 2. Verify with target and accept
            (accepted, accepted_pos, n_acc, n_prop, best_path_len,
             new_t_past) = self._verify_and_accept(
                tree, t_past, t_last_logits, current_abs_pos
            )

            t_past = new_t_past

            tot_acc += n_acc
            tot_prop += n_prop
            tot_path_acc += n_acc
            tot_path_len += best_path_len

            # Check for EOS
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

            # 3. Rebuild both models' KV caches with accepted tokens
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
                input_ids=rebuild_ids,
                attention_mask=t_mask,
                position_ids=t_pid,
                past_key_values=new_t_past,
                use_cache=True,
                return_dict=True,
            )
            t_past = t_out.past_key_values
            t_last_logits = t_out.logits[:, -1:, :]

            # Rebuild draft KV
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
                input_ids=d_rebuild_ids,
                attention_mask=d_mask,
                position_ids=d_pid,
                past_key_values=d_past_snapshot,
                use_cache=True,
                return_dict=True,
            )
            d_past = d_out.past_key_values
            d_last_logits = d_out.logits[:, -1:, :]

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
                        default="deepseek-ai/DeepSeek-V2-Lite",
                        help="HuggingFace model ID for the target model")
    parser.add_argument("--draft-model", type=str,
                        default="TechxGenus/DeepSeek-V2-Lite-AWQ",
                        help="HuggingFace model ID for the draft model")
    parser.add_argument("--target-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Dtype for the target model")
    parser.add_argument("--draft-dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Dtype for the draft model")

    # Generation arguments
    parser.add_argument("--prompt", type=str,
                        default="The future of artificial intelligence is",
                        help="Input prompt for generation")
    parser.add_argument("--max-new-tokens", type=int, default=100,
                        help="Maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Target sampling temperature (0.0 = greedy)")

    # Tree speculative decoding arguments
    parser.add_argument("--tree-width", type=int, default=3,
                        help="Top-k branches at each tree node")
    parser.add_argument("--tree-depth", type=int, default=4,
                        help="Maximum depth of the draft tree")
    parser.add_argument("--max-draft-tokens", type=int, default=20,
                        help="Maximum total nodes in the draft tree")
    parser.add_argument("--draft-temperature", type=float, default=None,
                        help="Draft probability sharpening temperature. "
                             "If not set, auto-selects: 0.2 for greedy "
                             "(target temp=0), 1.0 otherwise. "
                             "Lower values sharpen the draft distribution, "
                             "preventing cumulative probability divergence "
                             "at deeper tree levels.")

    # Run mode
    parser.add_argument("--mode", type=str, default="generate",
                        choices=["generate", "test", "benchmark"],
                        help="Run mode: generate, test (correctness), "
                             "benchmark (speed comparison)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-step decoding statistics")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def load_models(args):
    """Load target model, draft model, and tokenizer."""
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

    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return target_model, draft_model, tokenizer, t_dev, d_dev


def make_decoder(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """Create a TreeSpeculativeDecoderDeepSeek from CLI args."""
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
    )


def print_stats(stats, prompt, decoder):
    """Print generation statistics."""
    print(f"\n{'='*70}")
    print("GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"Prompt:             {prompt}")

    text = decoder.tok.decode(stats['token_ids'].tolist(), skip_special_tokens=True)
    print(f"Output:             {text[:300]}...")

    print(f"Temperature:        {stats['temperature']}")
    draft_temp_str = f"{stats['draft_temperature']}"
    if stats['temperature'] < 1e-8 and stats['draft_temperature'] == 0.2:
        draft_temp_str += "  (auto: greedy sharpening)"
    print(f"Draft temperature:  {draft_temp_str}")
    print(f"Tree config:        width={stats['tree_width']}, "
          f"depth={stats['tree_depth']}, "
          f"max_draft={stats['max_draft_tokens']}")
    print(f"Tokens generated:   {stats['total_generated_tokens']}")
    print(f"Decode steps:       {stats['steps']}")
    print(f"Tree utilization:   {stats['tree_utilization']:.1%}  "
          f"(accepted_nodes / total_tree_nodes)")
    print(f"Path accept rate:   {stats['path_accept_rate']:.1%}  "
          f"(accepted_on_path / path_length)")
    print(f"Avg accepted/step:  {stats['avg_accepted_per_step']:.1f}")
    print(f"Avg tokens/step:    {stats['avg_tokens_per_step']:.1f}  "
          f"(including bonus)")
    print(f"Tokens/sec:         {stats['tokens_per_second']:.2f}")
    print(f"Wall time:          {stats['time_seconds']:.2f}s")
    print(f"{'='*70}")


def run_generate(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """Single generation run."""
    decoder = make_decoder(args, target_model, draft_model, tokenizer, t_dev, d_dev)

    text, stats = decoder.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        verbose=args.verbose,
    )

    print_stats(stats, args.prompt, decoder)
    return text, stats


def run_test(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """Correctness test: self-speculative (draft=target) must match greedy."""
    d_dtype = get_model_dtype(draft_model)

    print(f"\n{'='*70}")
    print("TEST: Self-speculative (draft=target=draft_model, temp=0)")
    print(f"{'='*70}")

    plen = tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[1]

    # Greedy reference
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

    # Tree speculative (self-draft, temp=0 forced, draft_temp=0.2)
    torch.manual_seed(args.seed)
    tree_spec_self = TreeSpeculativeDecoderDeepSeek(
        target_model=draft_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=args.tree_width,
        tree_depth=args.tree_depth,
        max_draft_tokens=args.max_draft_tokens,
        temperature=0.0,
        draft_temperature=0.2,
        target_device=d_dev,
        draft_device=d_dev,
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
        print(f"\n✅✅✅ TEST PASSED: Tree spec matches greedy ✅✅✅")
    else:
        print(f"\n❌ TEST FAILED: Mismatch")
        for i in range(min(len(spec_ids), len(std_ids))):
            if spec_ids[i] != std_ids[i]:
                print(f"  First diff at pos {i}: "
                      f"spec={spec_ids[i].item()}, std={std_ids[i].item()}")
                break


def run_benchmark(args, target_model, draft_model, tokenizer, t_dev, d_dev):
    """Speed comparison: standard autoregressive vs tree speculative."""
    plen = tokenizer(args.prompt, return_tensors="pt")["input_ids"].shape[1]

    print(f"\n{'='*70}")
    print(f"BENCHMARK: {args.max_new_tokens} tokens, "
          f"temperature={args.temperature}, "
          f"draft_temperature={args.draft_temperature}")
    print(f"{'='*70}")

    # Standard autoregressive
    print(f"\n[1] Standard autoregressive...")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = args.temperature
    else:
        gen_kwargs["do_sample"] = False
    std_out = target_model.generate(
        **tokenizer(args.prompt, return_tensors="pt").to(t_dev),
        **gen_kwargs,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    std_time = time.time() - t0
    std_gen = std_out.shape[1] - plen

    # Tree speculative
    print(f"[2] Tree Speculative (w={args.tree_width}, d={args.tree_depth}, "
          f"draft_t={args.draft_temperature})...")
    torch.manual_seed(args.seed)
    decoder = make_decoder(args, target_model, draft_model, tokenizer, t_dev, d_dev)
    _, st = decoder.generate(
        args.prompt, max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id, verbose=args.verbose
    )

    hdr = (f"{'Method':<50} {'Time':>7} {'Tok/s':>7} "
           f"{'TreeUtil':>8} {'PathRate':>8} {'Tok/Step':>8} {'Steps':>6}")
    print(f"\n{hdr}")
    print("-" * len(hdr))
    print(f"{'Standard autoregressive':<50} "
          f"{std_time:>6.2f}s {std_gen / std_time:>6.1f} "
          f"{'—':>8} {'—':>8} {'1.0':>8} {std_gen:>6}")
    print(f"{'Tree Spec (draft + target)':<50} "
          f"{st['time_seconds']:>6.2f}s "
          f"{st['tokens_per_second']:>6.1f} "
          f"{st['tree_utilization']:>7.1%} "
          f"{st['path_accept_rate']:>7.1%} "
          f"{st['avg_tokens_per_step']:>7.1f} "
          f"{st['steps']:>6}")

    sp = std_time / st['time_seconds']
    print(f"\n  → {'✅ Speedup' if sp > 1 else '⚠️  Slowdown'}: {sp:.2f}x")
    print(f"  Draft temperature used: {st['draft_temperature']}")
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