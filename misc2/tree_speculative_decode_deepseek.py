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
"""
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
    """
    
    def __init__(self, top_k: int, device: torch.device, dtype: torch.dtype):
        self.top_k = top_k
        self.device = device
        self.dtype = dtype
        self.logsoftmax = torch.nn.LogSoftmax(dim=-1)
        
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
    
    def add_initial_level(self, logits: torch.Tensor):
        """
        Create the first level of the tree from the last logits.
        logits: [vocab_size] or [1, vocab_size]
        """
        if logits.dim() == 2:
            logits = logits[0]
        log_probs = self.logsoftmax(logits)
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
        log_probs = self.logsoftmax(logits)
        topk = torch.topk(log_probs, self.top_k, dim=-1)
        # topk.indices: [top_k, top_k], topk.values: [top_k, top_k]
        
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
        # Map each new leaf → its parent's index in the previous active_leaves
        parent_map = {id(leaf): i for i, leaf in enumerate(self.active_leaves)}
        parent_indices = torch.tensor(
            [parent_map[id(n.parent)] for n in new_leaves],
            device=self.device
        )
        
        # Inherit parent's mask row and add self-attention
        inherited = self._inference_mask[:, :, parent_indices, :]  # [1,1,k, prev_kv]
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
        
        # All active leaves are at the same depth
        depth = self.active_leaves[0].depth
        position_ids = torch.full_like(input_ids, past_kv_len + depth - 1)
        
        # Build mask: [past_tokens: all attend] + [tree_tokens: use inference_mask]
        # past_tokens = prefix KV that the draft model already has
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
            draft_nodes: List[TreeNode] — the selected nodes (for debugging)
        """
        all_nodes = self.get_all_nodes_bfs()
        
        # Select top nodes by cumulative probability
        all_nodes.sort(key=lambda n: n.cumulative_log_prob, reverse=True)
        draft_nodes = all_nodes[:max_draft_tokens]
        
        # Sort by creation order (ensures parents come before children)
        draft_nodes.sort(key=lambda n: n.node_id)
        
        N = len(draft_nodes)
        
        # Token IDs
        draft_token_ids = torch.tensor(
            [[n.token_id for n in draft_nodes]],
            device=self.device
        )
        
        # Position IDs (depth - 1, since depth=1 means position offset 0)
        tree_position_ids = torch.tensor(
            [n.depth - 1 for n in draft_nodes],
            device=self.device
        )
        
        # Build tree attention mask: node i can attend to node j
        # iff j is an ancestor of i (or j == i)
        node_id_to_idx = {n.node_id: i for i, n in enumerate(draft_nodes)}
        tree_mask = torch.eye(N, device=self.device, dtype=torch.bool)
        
        for i, node in enumerate(draft_nodes):
            # Walk up the parent chain
            curr = node.parent
            while curr is not None and curr.node_id in node_id_to_idx:
                parent_idx = node_id_to_idx[curr.node_id]
                tree_mask[i, parent_idx] = True
                curr = curr.parent
        
        tree_mask_float = tree_mask.to(self.dtype).unsqueeze(0).unsqueeze(0)  # [1,1,N,N]
        
        # Build retrieve_indices: each row is a root-to-leaf path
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
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]


def build_decode_mask(kv_len: int, device, dtype):
    """All-ones mask for single-token decode (attend to everything)."""
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)


def build_tree_verify_mask(
    tree_mask_float: torch.Tensor,  # [1, 1, N, N] in dtype
    past_kv_len: int,
    device, dtype
) -> torch.Tensor:
    """
    Build 4D attention mask for tree verification on the target model.
    
    Layout (for new tokens only, past KV is handled by the cache):
        - Left block [N, past_kv_len]: all 1.0 (attend to entire prefix)
        - Right block [N, N]: the tree mask (ancestor relationship)
    
    Result shape: [1, 1, N, past_kv_len + N]
    """
    N = tree_mask_float.shape[2]
    
    # All draft nodes can attend to the entire prefix
    prefix_attend = torch.ones(
        1, 1, N, past_kv_len,
        dtype=dtype, device=device
    )
    
    # Tree structure attention among draft nodes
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
    
    Args:
        pkv: KV cache with shape [B, H, prefix_len + N, D] per tensor
        prefix_len: length of the accepted prefix
        selected_indices: indices into the tree portion (0-based within tree)
    
    Returns:
        New KV cache with shape [B, H, prefix_len + len(selected_indices), D]
    """
    if pkv is None:
        return None
    
    result = []
    for layer in pkv:
        new_layer = []
        for t in layer:
            prefix = t[:, :, :prefix_len, :]
            tree_part = t[:, :, prefix_len:, :]
            # FIX: move indices to the same device as the tensor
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
       - Start from last accepted token's logits
       - At each depth, expand top-k leaves, prune to global top-k
    2. VERIFY: Feed ALL tree nodes to target model in ONE forward pass
       - Use tree attention mask so each node only sees its ancestors
    3. ACCEPT: Find the longest accepted path using greedy matching
       - Walk each root-to-leaf path, compare target argmax vs draft token
       - Keep the path with the most consecutive matches
    4. REBUILD: Update both models' KV caches with accepted tokens
    """
    
    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        tree_width: int = 3,     # top-k branches at each node
        tree_depth: int = 4,     # max tree depth
        max_draft_tokens: int = 20,  # max total nodes in the tree
        temperature: float = 0.0,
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
        input_ids: [1, top_k]
        attention_mask: [1, 1, top_k, kv_len + tree_kv_len]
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
        
        Args:
            draft_token_ids: [1, N] — all draft tokens
            tree_mask: [1, 1, N, N] — tree attention mask (1.0/0.0)
            tree_pos_ids: [N] — position offsets (0-based from prefix end)
            past: target KV cache (prefix only)
            prefix_abs_pos: absolute position of prefix end
            device, dtype: target model's device and dtype
        
        Returns:
            logits: [1, N, vocab_size]
            new_past: updated KV cache (prefix + tree nodes)
        """
        pk = kv_seq_len(past)
        N = draft_token_ids.shape[1]
        
        # Build full attention mask
        full_mask = build_tree_verify_mask(tree_mask, pk, device, dtype)
        
        # Absolute position IDs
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
        
        Args:
            draft_past: draft model's KV cache (prefix tokens)
            last_logits: logits from the last prefix token [1, 1, vocab] or [vocab]
            prefix_len: absolute position of prefix end
        
        Returns:
            tree: DraftTree object with all nodes
            draft_past_snapshot: KV cache snapshot before tree growth (for rebuild)
        """
        # Snapshot draft KV before tree expansion
        draft_past_snapshot = clone_kv(draft_past)
        
        # Initialize tree
        tree = DraftTree(
            top_k=self.tree_width,
            device=self.d_dev,
            dtype=self.d_dtype,
        )
        
        if last_logits.dim() == 3:
            last_logits = last_logits[0, -1]
        elif last_logits.dim() == 2:
            last_logits = last_logits[0]
        
        tree.add_initial_level(last_logits)
        
        current_past = draft_past
        past_kv_base = kv_seq_len(draft_past)
        
        for depth_step in range(self.tree_depth - 1):
            # Get inference inputs for current active leaves
            input_ids, attn_mask, pos_ids = tree.get_draft_inference_inputs(past_kv_base)
            
            # Draft model forward
            logits, current_past = self._draft_tree_expand(
                self.draft, input_ids, attn_mask, pos_ids,
                current_past, self.d_dev
            )
            
            # Grow tree with new logits
            tree.grow(logits[0])  # logits[0] shape: [top_k, vocab]
        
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
            n_accepted: number of tokens accepted from the draft
            n_proposed: total number of draft tokens
        """
        # Finalize tree → get verification inputs
        (draft_token_ids, tree_mask_float, tree_pos_ids,
         retrieve_indices, draft_nodes) = tree.finalize(self.max_draft_tokens)
        
        N = len(draft_nodes)
        
        if N == 0:
            # No draft tokens — just sample from target
            if target_last_logits.dim() == 3:
                target_last_logits = target_last_logits[0, -1]
            elif target_last_logits.dim() == 2:
                target_last_logits = target_last_logits[0]
            tok = target_last_logits.argmax().item()
            return [tok], [prefix_abs_pos], 0, 0, target_past
        
        # Snapshot target KV
        target_past_snapshot = clone_kv(target_past)
        
        # Verify all tree nodes in one forward pass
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
        # verify_logits: [1, N, vocab_size]
        
        # Get target's prediction for position before the tree
        if target_last_logits.dim() == 3:
            target_last_logits = target_last_logits[0, -1]
        elif target_last_logits.dim() == 2:
            target_last_logits = target_last_logits[0]
        
        target_prefix_token = target_last_logits.argmax().item()
        
        # Now walk each candidate path (from retrieve_indices)
        # For each path, check how many consecutive tokens match target's greedy
        #
        # Path structure:
        #   - Position 0 in path: first draft token (child of prefix)
        #     → compare with target_prefix_token (argmax of target_last_logits)
        #   - Position i in path (i>0): draft token at path[i]
        #     → compare with argmax of verify_logits[:, path[i-1], :]
        
        best_path_idx = 0
        best_accept_len = 0
        best_bonus_token = target_prefix_token  # fallback
        
        num_paths = retrieve_indices.shape[0]
        
        for p in range(num_paths):
            path = retrieve_indices[p]
            # Filter out -1 padding
            valid_path = path[path >= 0].tolist()
            
            if len(valid_path) == 0:
                continue
            
            accept_count = 0
            
            for step, node_idx in enumerate(valid_path):
                draft_tok = draft_nodes[node_idx].token_id
                
                if step == 0:
                    # Compare against target's prediction from prefix logits
                    target_tok = target_prefix_token
                else:
                    # Compare against target's prediction from previous node's logits
                    prev_idx = valid_path[step - 1]
                    target_tok = verify_logits[0, prev_idx].argmax().item()
                
                if draft_tok == target_tok:
                    accept_count += 1
                else:
                    break
            
            if accept_count > best_accept_len:
                best_accept_len = accept_count
                best_path_idx = p
                # Bonus token: target's prediction for the last accepted node
                if accept_count > 0 and accept_count == len(valid_path):
                    # All accepted → bonus from last node's logits
                    last_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_idx].argmax().item()
                elif accept_count > 0:
                    # Partial accept → correction token from target
                    last_accepted_idx = valid_path[accept_count - 1]
                    best_bonus_token = verify_logits[0, last_accepted_idx].argmax().item()
                else:
                    best_bonus_token = target_prefix_token
        
        # Build accepted token list
        best_path = retrieve_indices[best_path_idx]
        valid_best_path = best_path[best_path >= 0].tolist()
        
        accepted_tokens = []
        accepted_node_indices = []  # indices into draft_nodes / verify KV
        
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_tokens.append(draft_nodes[node_idx].token_id)
            accepted_node_indices.append(node_idx)
        
        # Add the bonus/correction token
        accepted_tokens.append(best_bonus_token)
        
        # Compute absolute positions for accepted tokens
        accepted_positions = []
        for step in range(best_accept_len):
            node_idx = valid_best_path[step]
            accepted_positions.append(prefix_abs_pos + draft_nodes[node_idx].depth - 1)
        # Bonus token position
        if best_accept_len > 0:
            last_node = draft_nodes[valid_best_path[best_accept_len - 1]]
            accepted_positions.append(prefix_abs_pos + last_node.depth)
        else:
            accepted_positions.append(prefix_abs_pos)
        
        # Rebuild target KV cache: keep prefix + accepted nodes only
        if best_accept_len > 0:
            selected = torch.tensor(accepted_node_indices, device=self.t_dev)
            new_target_past = select_and_compact_kv(
                verify_past,
                kv_seq_len(target_past_snapshot),
                selected
            )
        else:
            # Nothing accepted from tree → revert to snapshot
            new_target_past = target_past_snapshot
        
        return (
            accepted_tokens,
            accepted_positions,
            best_accept_len,
            N,  # total proposed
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
        
        Returns:
            text: generated text
            stats: dict with accept_rate, speed, etc.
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
        t0 = time.time()
        
        while tot_gen < max_new_tokens:
            current_abs_pos = plen + tot_gen
            
            # 1. Build draft tree
            tree, d_past_snapshot = self._build_draft_tree(
                d_past, d_last_logits, current_abs_pos
            )
            
            # 2. Verify with target and accept
            (accepted, accepted_pos, n_acc, n_prop, 
             new_t_past) = self._verify_and_accept(
                tree, t_past, t_last_logits, current_abs_pos
            )
            
            t_past = new_t_past
            
            tot_acc += n_acc
            tot_prop += n_prop
            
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
            # Target: already updated in _verify_and_accept
            # Now feed accepted tokens to target to get proper KV and last logits
            rebuild_ids = torch.tensor([final_accepted], device=self.t_dev)
            rebuild_n = len(final_accepted)
            
            t_pk = kv_seq_len(new_t_past)
            if rebuild_n == 1:
                t_mask = build_decode_mask(t_pk + 1, self.t_dev, self.t_dtype)
                t_pid = torch.tensor([[current_abs_pos]], device=self.t_dev)
            else:
                # Build causal mask for rebuild sequence
                # Each token can see all past + previous tokens in rebuild
                t_mask = torch.ones(
                    1, 1, rebuild_n, t_pk + rebuild_n,
                    dtype=self.t_dtype, device=self.t_dev
                )
                # Apply causal within rebuild block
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
            
            # Rebuild draft KV: restart from snapshot, feed accepted tokens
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
                rate = tot_acc / max(tot_prop, 1)
                speed = tot_gen / (time.time() - t0 + 1e-6)
                print(
                    f"Step {steps}: accepted={n_acc}/{n_prop}, "
                    f"rate={rate:.1%}, speed={speed:.1f} tok/s, "
                    f"gen={tot_gen}, cache_t={kv_seq_len(t_past)}, "
                    f"cache_d={kv_seq_len(d_past)}"
                )
        
        if tot_gen > max_new_tokens:
            tot_gen = max_new_tokens
        
        gen = tokens[plen:plen + tot_gen]
        text = self.tok.decode(gen, skip_special_tokens=True)
        dt = time.time() - t0
        
        return text, {
            "accept_rate": tot_acc / max(tot_prop, 1),
            "total_generated_tokens": tot_gen,
            "steps": steps,
            "time_seconds": dt,
            "tokens_per_second": tot_gen / max(dt, 1e-6),
            "token_ids": torch.tensor(gen),
            "tree_width": self.tree_width,
            "tree_depth": self.tree_depth,
            "max_draft_tokens": self.max_draft_tokens,
            "temperature": self.temp,
        }


# ============================================================================
# Main: Tests
# ============================================================================

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.empty_cache()
    
    TARGET_MODEL = "deepseek-ai/DeepSeek-V2-Lite"
    DRAFT_MODEL = "TechxGenus/DeepSeek-V2-Lite-AWQ"
    
    print(f"Target: {TARGET_MODEL}")
    print(f"Draft:  {DRAFT_MODEL}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading target model (BF16)...")
    target_model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL, trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="eager",
    )
    target_model.eval()
    t_dev = next(target_model.parameters()).device
    t_dtype = get_model_dtype(target_model)
    print(f"  Target on: {t_dev}, dtype: {t_dtype}")
    
    print("Loading draft model (AWQ)...")
    draft_model = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL, trust_remote_code=True,
        torch_dtype=torch.float16, device_map="auto",
    )
    draft_model.eval()
    d_dev = next(draft_model.parameters()).device
    d_dtype = get_model_dtype(draft_model)
    print(f"  Draft on: {d_dev}, dtype: {d_dtype}")
    
    prompt = "The future of artificial intelligence is"
    plen = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
    
    # ======================================================================
    # TEST 0: Tree mask consistency checks
    # ======================================================================
    print("\n" + "=" * 70)
    print("TEST 0: Tree mask construction sanity check")
    print("=" * 70)
    
    # Build a small tree manually and verify mask is correct
    test_tree = DraftTree(top_k=2, device=d_dev, dtype=d_dtype)
    
    # Simulate: root → [A, B], A → [C, D], B → [E, F]
    # After finalize, mask should show:
    #   C can see: A, C  (and prefix)
    #   D can see: A, D
    #   E can see: B, E
    #   F can see: B, F
    #   A can see: A
    #   B can see: B
    
    fake_logits_l0 = torch.randn(100, device=d_dev)
    fake_logits_l0[10] = 100.0  # token A
    fake_logits_l0[20] = 99.0   # token B
    test_tree.add_initial_level(fake_logits_l0)
    
    fake_logits_l1 = torch.randn(2, 100, device=d_dev)
    fake_logits_l1[0, 30] = 100.0  # C (child of A)
    fake_logits_l1[0, 40] = 99.0   # D (child of A)
    fake_logits_l1[1, 50] = 98.0   # E (child of B)
    fake_logits_l1[1, 60] = 97.0   # F (child of B)
    test_tree.grow(fake_logits_l1)
    
    _, tree_mask, tree_pos, retrieve_idx, nodes = test_tree.finalize(6)
    
    print(f"Tree has {len(nodes)} nodes")
    for i, n in enumerate(nodes):
        parent_id = n.parent.token_id if n.parent else "root"
        print(f"  Node {i}: token={n.token_id}, depth={n.depth}, parent_token={parent_id}")
    print(f"\nTree mask (1=attend, 0=masked):")
    print(tree_mask[0, 0].cpu().numpy())
    print(f"\nPosition IDs: {tree_pos.cpu().numpy()}")
    print(f"Retrieve indices:\n{retrieve_idx.cpu().numpy()}")
    
    # Verify mask properties
    mask_np = tree_mask[0, 0].cpu().numpy()
    all_ok = True
    for i in range(len(nodes)):
        # Self-attention
        if mask_np[i, i] != 1.0:
            print(f"❌ Node {i} cannot attend to itself!")
            all_ok = False
        # Check ancestor chain
        curr = nodes[i]
        node_id_map = {n.node_id: j for j, n in enumerate(nodes)}
        while curr.parent is not None and curr.parent.node_id in node_id_map:
            pidx = node_id_map[curr.parent.node_id]
            if mask_np[i, pidx] != 1.0:
                print(f"❌ Node {i} cannot attend to ancestor {pidx}!")
                all_ok = False
            curr = curr.parent
    
    if all_ok:
        print("\n✅ Tree mask construction is correct!")
    
    # ======================================================================
    # TEST 1: Self-speculative tree (draft=target=AWQ, temp=0)
    # ======================================================================
    print("\n" + "=" * 70)
    print("TEST 1: Self-speculative tree (draft=target=AWQ, temp=0)")
    print("=" * 70)
    
    # First, generate reference with greedy decoding
    torch.manual_seed(42)
    inp_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(d_dev)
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
        
        for step in range(30):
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
    
    std_ids = gen[0, plen:plen + 30].cpu()
    print(f"Greedy reference (first 10): {std_ids[:10].tolist()}")
    print(f"Text: {tokenizer.decode(std_ids, skip_special_tokens=True)}")
    
    # Now tree speculative (self-draft)
    torch.manual_seed(42)
    tree_spec_self = TreeSpeculativeDecoderDeepSeek(
        target_model=draft_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=3,
        tree_depth=3,
        max_draft_tokens=15,
        temperature=0.0,
        target_device=d_dev,
        draft_device=d_dev,
    )
    output_self, stats_self = tree_spec_self.generate(
        prompt, max_new_tokens=30, eos_token_id=None, verbose=True
    )
    spec_ids = stats_self["token_ids"][:30]
    
    print(f"\nTree Spec IDs (first 10): {spec_ids[:10].tolist()}")
    print(f"Greedy    IDs (first 10): {std_ids[:10].tolist()}")
    print(f"Accept rate: {stats_self['accept_rate']:.1%}")
    print(f"Speed: {stats_self['tokens_per_second']:.1f} tok/s")
    
    if torch.equal(spec_ids, std_ids):
        print("\n✅✅✅ TEST 1 PASSED: Tree spec matches greedy ✅✅✅")
    else:
        print("\n❌ TEST 1: Mismatch")
        for i in range(min(len(spec_ids), len(std_ids))):
            if spec_ids[i] != std_ids[i]:
                print(f"  First diff at pos {i}: spec={spec_ids[i].item()}, std={std_ids[i].item()}")
                break
    
    # ======================================================================
    # TEST 2: AWQ draft + BF16 target (realistic tree speculative)
    # ======================================================================
    print("\n" + "=" * 70)
    print("TEST 2: Tree Speculative (AWQ draft + BF16 target)")
    print("=" * 70)
    
    torch.manual_seed(42)
    tree_spec = TreeSpeculativeDecoderDeepSeek(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=3,
        tree_depth=4,
        max_draft_tokens=20,
        temperature=0.0,
        target_device=t_dev,
        draft_device=d_dev,
    )
    output_tree, stats_tree = tree_spec.generate(
        prompt, max_new_tokens=100,
        eos_token_id=tokenizer.eos_token_id, verbose=True
    )
    
    print(f"\nGenerated: {output_tree[:200]}...")
    print(f"Accept rate: {stats_tree['accept_rate']:.1%}")
    print(f"Speed: {stats_tree['tokens_per_second']:.1f} tok/s")
    print(f"Steps: {stats_tree['steps']}")
    print(f"Tree config: width={stats_tree['tree_width']}, "
          f"depth={stats_tree['tree_depth']}, "
          f"max_draft={stats_tree['max_draft_tokens']}")
    print("\n✅✅✅ TEST 2 COMPLETED ✅✅✅")
    
    # ======================================================================
    # TEST 3: Speed Comparison (standard vs tree speculative)
    # ======================================================================
    print("\n" + "=" * 70)
    print("TEST 3: Speed Comparison")
    print("=" * 70)
    
    max_tok = 100
    
    # Standard autoregressive
    print(f"\n[1] Standard target ({max_tok} tokens)...")
    torch.manual_seed(123)
    torch.cuda.synchronize()
    t0 = time.time()
    std_out = target_model.generate(
        **tokenizer(prompt, return_tensors="pt").to(t_dev),
        max_new_tokens=max_tok, do_sample=False, temperature=0.0,
        pad_token_id=tokenizer.eos_token_id
    )
    torch.cuda.synchronize()
    std_time = time.time() - t0
    std_gen = std_out.shape[1] - plen
    
    # Tree speculative
    print(f"[2] Tree Speculative ({max_tok} tokens)...")
    torch.manual_seed(123)
    tree_spec2 = TreeSpeculativeDecoderDeepSeek(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        tree_width=3,
        tree_depth=4,
        max_draft_tokens=20,
        temperature=0.0,
        target_device=t_dev,
        draft_device=d_dev,
    )
    _, st2 = tree_spec2.generate(
        prompt, max_new_tokens=max_tok, eos_token_id=None, verbose=False
    )
    
    print(f"\n{'Method':<50} {'Time':>7} {'Tok/s':>7} {'Accept':>7} {'Steps':>6}")
    print("-" * 80)
    print(f"{'Standard (BF16 autoregressive)':<50} "
          f"{std_time:>6.2f}s {std_gen / std_time:>6.1f} {'—':>7} {'—':>6}")
    print(f"{'Tree Spec (AWQ draft + BF16 target)':<50} "
          f"{st2['time_seconds']:>6.2f}s "
          f"{st2['tokens_per_second']:>6.1f} "
          f"{st2['accept_rate']:>6.1%} "
          f"{st2['steps']:>6}")
    
    sp = std_time / st2['time_seconds']
    print(f"\n  → {'✅ Speedup' if sp > 1 else '⚠️  Slowdown'}: {sp:.2f}x")
    
    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED")
    print("=" * 70)