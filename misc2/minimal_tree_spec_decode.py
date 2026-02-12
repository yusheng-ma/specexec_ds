"""
Minimal Tree Speculative Decoding Script
=========================================
A self-contained, single-file implementation of tree-based speculative decoding,
extracted and simplified from the NYCU-EDgeAi/subspec repository.

Compatible with older transformers (4.4x) that use DynamicCache.

Usage:
  python minimal_tree_spec_decode.py \
      --target-model Qwen/Qwen2.5-7B-Instruct \
      --draft-model  Qwen/Qwen2.5-0.5B-Instruct \
      --prompt "Explain tree speculative decoding in 3 sentences." \
      --max-new-tokens 128 \
      --topk 4 \
      --max-depth 4

Requirements:
  pip install torch transformers accelerate
"""

import argparse
import time
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


# ============================================================================
# 1. CPU Tree Data Structures
# ============================================================================

class TreeNode:
    __slots__ = ("parent", "children", "depth", "token_id", "cumulative_prob")

    def __init__(self, parent: Optional[int], token_id: int, cumulative_prob: float, depth: int):
        self.parent = parent
        self.children: List[int] = []
        self.depth = depth
        self.token_id = token_id
        self.cumulative_prob = cumulative_prob


class Tree:
    """
    CPU-based tree that the draft model builds and the target model verifies.
    Mirrors specdecodes/models/utils/cpu_tree.py from the subspec repo.
    """

    def __init__(self, root_token_id: int):
        root = TreeNode(parent=None, token_id=root_token_id, cumulative_prob=1.0, depth=0)
        self.nodes: List[TreeNode] = [root]
        self.available_leaves: List[int] = [0]

    def add_depth_layer(
        self,
        token_ids: torch.Tensor,
        token_probs: torch.Tensor,
        parent_indices: torch.Tensor,
    ):
        old_size = len(self.nodes)
        new_leaves = []
        probs_flat = token_probs.view(-1).tolist()
        for i, (p_idx, t_id, pr) in enumerate(
            zip(parent_indices.tolist(), token_ids.tolist(), probs_flat)
        ):
            parent_idx = self.available_leaves[p_idx]
            parent_node = self.nodes[parent_idx]
            node = TreeNode(
                parent=parent_idx, token_id=t_id,
                cumulative_prob=pr, depth=parent_node.depth + 1,
            )
            parent_node.children.append(old_size + i)
            new_leaves.append(old_size + i)
            self.nodes.append(node)
        self.available_leaves = new_leaves

    def size(self) -> int:
        return len(self.nodes)

    def get_token_ids(self) -> torch.Tensor:
        return torch.tensor([n.token_id for n in self.nodes], dtype=torch.long)

    def get_depths(self) -> torch.Tensor:
        return torch.tensor([n.depth for n in self.nodes], dtype=torch.long)

    def get_children_indices(self, node_idx: int) -> List[int]:
        return self.nodes[node_idx].children

    def create_attention_mask(self, prefix_length: int, device="cpu",
                              dtype=torch.float32) -> torch.Tensor:
        """
        Build a 4-D float causal tree attention mask for HuggingFace models.
        Returns shape [1, 1, N, prefix_length + N].
          0.0   = attend
          -inf  = block
        """
        n = len(self.nodes)
        ancestor = torch.zeros(n, n, dtype=torch.bool)
        for i in range(n):
            ancestor[i, i] = True
            p = self.nodes[i].parent
            while p is not None:
                ancestor[i, p] = True
                p = self.nodes[p].parent

        if prefix_length > 0:
            prefix = torch.ones(n, prefix_length, dtype=torch.bool)
            ancestor = torch.cat([prefix, ancestor], dim=1)

        float_mask = torch.where(
            ancestor, 0.0, torch.finfo(dtype).min
        ).to(dtype)
        return float_mask.unsqueeze(0).unsqueeze(0).to(device)

    def print_tree(self, tokenizer=None):
        def _tok(tid):
            return repr(tokenizer.decode([tid])) if tokenizer else str(tid)

        def _recurse(idx, prefix=""):
            children = self.nodes[idx].children
            for i, c in enumerate(children):
                last = i == len(children) - 1
                connector = "└── " if last else "├── "
                nd = self.nodes[c]
                print(f"{prefix}{connector}{_tok(nd.token_id)} (p={nd.cumulative_prob:.4f})")
                _recurse(c, prefix + ("    " if last else "│   "))

        root = self.nodes[0]
        print(f"{_tok(root.token_id)} (root)")
        _recurse(0)


# ============================================================================
# 2. Top-K Sampling
# ============================================================================

def topk_sampling(
    probs: torch.Tensor,
    parent_probs: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, num_parents, vocab = probs.shape
    global_scores = probs * parent_probs.unsqueeze(-1)
    flat = global_scores.view(batch, -1)
    k = min(k, flat.shape[1])
    topk_probs, topk_idx = torch.topk(flat, k, dim=1)
    parent_indices = (topk_idx // vocab).squeeze(0).long()
    token_ids = (topk_idx % vocab).squeeze(0).long()
    return token_ids, topk_probs, parent_indices


# ============================================================================
# 3. KV-Cache Helpers
# ============================================================================

def crop_kv_cache(cache: DynamicCache, max_len: int):
    """Crop a DynamicCache in-place so every layer has seq_len <= max_len."""
    for i in range(len(cache.key_cache)):
        if cache.key_cache[i].shape[2] > max_len:
            cache.key_cache[i] = cache.key_cache[i][:, :, :max_len, :]
            cache.value_cache[i] = cache.value_cache[i][:, :, :max_len, :]
    cache._seen_tokens = max_len


def kv_seq_len(cache: DynamicCache) -> int:
    if len(cache.key_cache) == 0:
        return 0
    return cache.key_cache[0].shape[2]


def reorder_target_kv(
    cache: DynamicCache,
    accepted_indices: List[int],
    offset: int,
):
    """Keep only accepted entries from the tree portion of the KV cache."""
    prefix_idx = torch.arange(offset, dtype=torch.long)
    accepted_idx = torch.tensor(accepted_indices, dtype=torch.long) + offset
    full_idx = torch.cat([prefix_idx, accepted_idx])
    for i in range(len(cache.key_cache)):
        dev = cache.key_cache[i].device
        idx = full_idx.to(dev)
        cache.key_cache[i] = cache.key_cache[i].index_select(2, idx)
        cache.value_cache[i] = cache.value_cache[i].index_select(2, idx)
    cache._seen_tokens = int(full_idx.shape[0])


# ============================================================================
# 4. Draft Speculation (builds the tree)
# ============================================================================

def _build_draft_leaf_mask(
    num_leaves: int, cur_kv_len: int, device, dtype
) -> torch.Tensor:
    """
    Build tree attention mask for draft model leaf-parallel forward.
    Shape: [1, 1, num_leaves, cur_kv_len + num_leaves]

    Each leaf attends to the entire prefix (0..cur_kv_len-1)
    and only to itself (not to other leaves at the same depth).
    """
    total = cur_kv_len + num_leaves
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, num_leaves, total), neg_inf, device=device, dtype=dtype)
    # Attend to all prefix KV entries
    mask[:, :, :, :cur_kv_len] = 0.0
    # Each leaf attends to itself only
    for i in range(num_leaves):
        mask[:, :, i, cur_kv_len + i] = 0.0
    return mask


@torch.no_grad()
def draft_speculate(
    draft_model: AutoModelForCausalLM,
    draft_kv: DynamicCache,
    last_token_id: torch.Tensor,
    topk: int,
    max_depth: int,
    temperature: float,
    device: torch.device,
    model_dtype: torch.dtype,
) -> Tuple[Tree, DynamicCache]:
    """
    Use the draft model to build a speculation tree.
    Mirrors ClassicSDDraftModel.speculate() in the subspec repo.
    """
    root_id = last_token_id[0, 0].item()
    tree = Tree(root_id)
    cur_kv_len = kv_seq_len(draft_kv)

    # --- Depth 0: root → first children ---
    cache_pos = torch.arange(cur_kv_len, cur_kv_len + 1, device=device)
    out = draft_model(
        last_token_id.to(device),
        past_key_values=draft_kv,
        cache_position=cache_pos,
        position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    draft_kv = out.past_key_values
    cur_kv_len += 1

    # Use float32 for sampling precision, regardless of model dtype
    logits = out.logits[:, -1:, :].float()
    probs = torch.softmax(logits / temperature, dim=-1)
    parent_probs = torch.ones(1, 1, device=device, dtype=torch.float32)

    token_ids, child_probs, parent_indices = topk_sampling(probs, parent_probs, topk)
    tree.add_depth_layer(token_ids, child_probs, parent_indices)
    parent_probs = child_probs

    # --- Depths 1..max_depth-1 ---
    for _ in range(max_depth - 1):
        num_leaves = len(tree.available_leaves)
        leaf_input = token_ids.unsqueeze(0).to(device)
        position_ids = torch.full(
            (1, num_leaves), cur_kv_len, device=device, dtype=torch.long
        )
        cache_pos = torch.arange(cur_kv_len, cur_kv_len + num_leaves, device=device)

        # Tree mask must match model dtype for SDPA
        mask = _build_draft_leaf_mask(num_leaves, cur_kv_len, device, model_dtype)

        out = draft_model(
            leaf_input,
            past_key_values=draft_kv,
            attention_mask=mask,
            position_ids=position_ids,
            cache_position=cache_pos,
            use_cache=True,
        )
        draft_kv = out.past_key_values
        cur_kv_len += num_leaves

        logits = out.logits.float()
        probs = torch.softmax(logits / temperature, dim=-1)

        token_ids, child_probs, parent_indices = topk_sampling(probs, parent_probs, topk)
        parent_probs = child_probs
        tree.add_depth_layer(token_ids, child_probs, parent_indices)

    return tree, draft_kv


# ============================================================================
# 5. Target Model: Tree Decoding
# ============================================================================

@torch.no_grad()
def target_tree_decode(
    target_model: AutoModelForCausalLM,
    target_kv: DynamicCache,
    tree: Tree,
    prefix_len: int,
    device: torch.device,
    model_dtype: torch.dtype,
) -> Tuple[torch.Tensor, DynamicCache]:
    """
    Forward ALL tree nodes through the target model in a single pass.
    Mirrors ClassicSDGeneratorBase._tree_decoding() in the subspec repo.
    """
    n = tree.size()
    node_ids = tree.get_token_ids().unsqueeze(0).to(device)
    depths = tree.get_depths()
    position_ids = (depths + prefix_len).unsqueeze(0).to(device)

    # Tree attention mask — must match model dtype
    tree_mask = tree.create_attention_mask(prefix_len, device=device, dtype=model_dtype)

    cur_kv_len = kv_seq_len(target_kv)
    cache_pos = torch.arange(cur_kv_len, cur_kv_len + n, device=device, dtype=torch.long)

    outputs = target_model(
        node_ids,
        past_key_values=target_kv,
        attention_mask=tree_mask,
        position_ids=position_ids,
        cache_position=cache_pos,
        use_cache=True,
    )
    return outputs.logits, outputs.past_key_values


# ============================================================================
# 6. Verification (greedy exact match)
# ============================================================================

@torch.no_grad()
def verify_tree(
    tree: Tree,
    logits: torch.Tensor,
    eos_token_id: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """
    Walk the tree greedily from root, comparing target argmax vs draft children.
    Mirrors the "exact" path in specdecodes/models/utils/tree_verify.py.
    """
    probs = torch.softmax(logits.squeeze(0).float(), dim=-1)
    accepted_tokens: List[int] = []
    accepted_indices: List[int] = []

    cur_idx = 0

    while True:
        target_token = probs[cur_idx].argmax().item()
        children = tree.get_children_indices(cur_idx)

        if not children:
            accepted_tokens.append(target_token)
            accepted_indices.append(cur_idx)
            break

        matched = None
        for c_idx in children:
            if tree.nodes[c_idx].token_id == target_token:
                matched = c_idx
                break

        accepted_tokens.append(target_token)
        accepted_indices.append(cur_idx)

        if matched is not None:
            if eos_token_id is not None and target_token == eos_token_id:
                break
            cur_idx = matched
        else:
            break

    return accepted_tokens, accepted_indices


# ============================================================================
# 7. Main Generation Loop
# ============================================================================

@torch.no_grad()
def generate_with_tree_spec_decode(
    target_model,
    draft_model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    topk: int = 4,
    max_depth: int = 4,
    temperature: float = 1.0,
    device: torch.device = torch.device("cuda"),
    model_dtype: torch.dtype = torch.float16,
):
    """
    End-to-end tree speculative decoding generation.

    Pipeline per iteration:
      1. Draft builds a speculation tree (topk children × max_depth levels).
      2. Target scores ALL tree nodes in one forward (tree attention mask).
      3. Verify: walk tree, accept longest matching path + bonus token.
      4. Reorder KV caches, append accepted tokens, repeat.
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    org_len = input_ids.shape[1]
    eos_token_id = tokenizer.eos_token_id

    # ---- Prefill target model ----
    print("[Prefill] Running target model on prompt...")
    target_kv = DynamicCache()
    cache_pos = torch.arange(0, org_len, device=device, dtype=torch.long)
    outputs = target_model(
        input_ids,
        past_key_values=target_kv,
        cache_position=cache_pos,
        position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    target_kv = outputs.past_key_values

    first_logits = outputs.logits[:, -1:, :]
    first_token = first_logits.argmax(dim=-1)
    generated_tokens = [first_token[0, 0].item()]
    input_ids = torch.cat([input_ids, first_token], dim=-1)

    # ---- Prefill draft model ----
    draft_kv = DynamicCache()
    cache_pos = torch.arange(0, input_ids.shape[1], device=device, dtype=torch.long)
    draft_out = draft_model(
        input_ids,
        past_key_values=draft_kv,
        cache_position=cache_pos,
        position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    draft_kv = draft_out.past_key_values

    total_generated = 1
    total_accepted = 0
    total_iterations = 0

    print("[Decode] Starting tree speculative decoding loop...\n")
    t0 = time.perf_counter()

    while total_generated < max_new_tokens:
        total_iterations += 1
        last_token = input_ids[:, -1:].clone()

        draft_kv_len_before = kv_seq_len(draft_kv)
        target_kv_len_before = kv_seq_len(target_kv)

        # Step 1: Draft speculates a tree
        tree, draft_kv = draft_speculate(
            draft_model, draft_kv, last_token,
            topk=topk, max_depth=max_depth,
            temperature=temperature, device=device,
            model_dtype=model_dtype,
        )

        # Step 2: Target scores all tree nodes at once
        prefix_len = input_ids.shape[1] - 1
        logits, target_kv = target_tree_decode(
            target_model, target_kv, tree,
            prefix_len=prefix_len, device=device,
            model_dtype=model_dtype,
        )

        # Step 3: Verify
        accepted_tokens, accepted_indices = verify_tree(
            tree, logits, eos_token_id=eos_token_id,
        )

        num_accepted = len(accepted_tokens)
        total_accepted += num_accepted - 1
        total_generated += num_accepted

        # Step 4: Reorder target KV cache
        reorder_target_kv(target_kv, accepted_indices, offset=target_kv_len_before)

        # Step 5: Rebuild draft KV cache
        crop_kv_cache(draft_kv, draft_kv_len_before)
        accepted_ids = torch.tensor([accepted_tokens], device=device, dtype=torch.long)
        dkv_len = kv_seq_len(draft_kv)
        cache_pos = torch.arange(dkv_len, dkv_len + num_accepted, device=device)
        draft_out = draft_model(
            accepted_ids,
            past_key_values=draft_kv,
            cache_position=cache_pos,
            position_ids=cache_pos.unsqueeze(0),
            use_cache=True,
        )
        draft_kv = draft_out.past_key_values

        # Append to sequence
        new_tokens = torch.tensor([accepted_tokens], device=device, dtype=torch.long)
        input_ids = torch.cat([input_ids, new_tokens], dim=-1)
        generated_tokens.extend(accepted_tokens)

        if eos_token_id is not None and accepted_tokens[-1] == eos_token_id:
            break
        if total_generated >= max_new_tokens:
            break

    elapsed = time.perf_counter() - t0
    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    print("=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"Prompt:            {prompt}")
    print(f"Output:            {output_text}")
    print(f"Tokens generated:  {total_generated}")
    print(f"Decode iterations: {total_iterations}")
    if total_iterations > 0:
        print(f"Avg accepted τ:    {total_accepted / total_iterations:.2f}")
    print(f"Tokens/sec:        {total_generated / elapsed:.2f}")
    print(f"Wall time:         {elapsed:.2f}s")
    print("=" * 60)

    return output_text


# ============================================================================
# 8. CLI Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Minimal Tree Speculative Decoding")
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", type=str,
                        default="Explain how speculative decoding accelerates LLM inference in 3 sentences.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--topk", type=int, default=4,
                        help="Number of top-K children at each tree depth")
    parser.add_argument("--max-depth", type=int, default=4,
                        help="Maximum depth of the speculation tree")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"Loading target model: {args.target_model}")
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=dtype, device_map=args.device
    )
    target_model.eval()

    print(f"Loading draft model:  {args.draft_model}")
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, torch_dtype=dtype, device_map=args.device
    )
    draft_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    generate_with_tree_spec_decode(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        topk=args.topk,
        max_depth=args.max_depth,
        temperature=args.temperature,
        device=device,
        model_dtype=dtype,
    )


if __name__ == "__main__":
    main()