"""
Correctness verification for minimal tree speculative decoding.

Core invariant (greedy / temperature=0):
  Tree speculative decoding output === Target-model-only greedy output
  (identical tokens AND identical length)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .minimal_tree_spec_decode import (
    Tree, topk_sampling, crop_kv_cache, kv_seq_len,
    draft_speculate, target_tree_decode, verify_tree, reorder_target_kv,
)


# ============================================================================
# Vanilla greedy baseline
# ============================================================================
@torch.no_grad()
def vanilla_greedy_decode(target_model, tokenizer, prompt, max_new_tokens, device):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated_tokens = []

    kv = DynamicCache()
    cache_pos = torch.arange(0, input_ids.shape[1], device=device, dtype=torch.long)
    out = target_model(
        input_ids, past_key_values=kv,
        cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    kv = out.past_key_values
    next_token = out.logits[:, -1:, :].argmax(dim=-1)
    generated_tokens.append(next_token[0, 0].item())

    eos_id = tokenizer.eos_token_id

    for _ in range(max_new_tokens - 1):
        cur_len = kv_seq_len(kv)
        cache_pos = torch.arange(cur_len, cur_len + 1, device=device, dtype=torch.long)
        out = target_model(
            next_token.to(device), past_key_values=kv,
            cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0),
            use_cache=True,
        )
        kv = out.past_key_values
        next_token = out.logits[:, -1:, :].argmax(dim=-1)
        tid = next_token[0, 0].item()
        generated_tokens.append(tid)
        if eos_id is not None and tid == eos_id:
            break

    return generated_tokens


# ============================================================================
# Spec decode that returns tokens (with exact max_new_tokens trimming)
# ============================================================================
@torch.no_grad()
def spec_decode_get_tokens(
    target_model, draft_model, tokenizer, prompt,
    max_new_tokens, topk, max_depth, device, model_dtype,
):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    eos_token_id = tokenizer.eos_token_id

    # Prefill target
    target_kv = DynamicCache()
    cache_pos = torch.arange(0, input_ids.shape[1], device=device, dtype=torch.long)
    outputs = target_model(
        input_ids, past_key_values=target_kv,
        cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    target_kv = outputs.past_key_values
    first_token = outputs.logits[:, -1:, :].argmax(dim=-1)
    generated_tokens = [first_token[0, 0].item()]
    input_ids = torch.cat([input_ids, first_token], dim=-1)

    # Prefill draft
    draft_kv = DynamicCache()
    cache_pos = torch.arange(0, input_ids.shape[1], device=device, dtype=torch.long)
    draft_out = draft_model(
        input_ids, past_key_values=draft_kv,
        cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0),
        use_cache=True,
    )
    draft_kv = draft_out.past_key_values

    total_generated = 1

    while total_generated < max_new_tokens:
        last_token = input_ids[:, -1:].clone()
        draft_kv_len_before = kv_seq_len(draft_kv)
        target_kv_len_before = kv_seq_len(target_kv)

        tree, draft_kv = draft_speculate(
            draft_model, draft_kv, last_token,
            topk=topk, max_depth=max_depth,
            temperature=0.0, device=device,
            model_dtype=model_dtype,
        )

        prefix_len = input_ids.shape[1] - 1
        logits, target_kv = target_tree_decode(
            target_model, target_kv, tree,
            prefix_len=prefix_len, device=device,
            model_dtype=model_dtype,
        )

        accepted_tokens, accepted_indices = verify_tree(
            tree, logits, eos_token_id=eos_token_id,
        )

        # ---- Trim to respect max_new_tokens exactly ----
        remaining = max_new_tokens - total_generated
        if len(accepted_tokens) > remaining:
            accepted_tokens = accepted_tokens[:remaining]
            accepted_indices = accepted_indices[:remaining]

        num_accepted = len(accepted_tokens)
        total_generated += num_accepted

        reorder_target_kv(target_kv, accepted_indices, offset=target_kv_len_before)

        crop_kv_cache(draft_kv, draft_kv_len_before)
        accepted_ids = torch.tensor([accepted_tokens], device=device, dtype=torch.long)
        dkv_len = kv_seq_len(draft_kv)
        cache_pos = torch.arange(dkv_len, dkv_len + num_accepted, device=device)
        draft_out = draft_model(
            accepted_ids, past_key_values=draft_kv,
            cache_position=cache_pos, position_ids=cache_pos.unsqueeze(0),
            use_cache=True,
        )
        draft_kv = draft_out.past_key_values

        new_tokens = torch.tensor([accepted_tokens], device=device, dtype=torch.long)
        input_ids = torch.cat([input_ids, new_tokens], dim=-1)
        generated_tokens.extend(accepted_tokens)

        if eos_token_id is not None and accepted_tokens[-1] == eos_token_id:
            break

    return generated_tokens


# ============================================================================
# Comparison
# ============================================================================
def compare_outputs(vanilla_tokens, spec_tokens, tokenizer):
    min_len = min(len(vanilla_tokens), len(spec_tokens))
    mismatches = 0
    first_mismatch = None

    print(f"\n{'='*70}")
    print(f"COMPARISON: vanilla={len(vanilla_tokens)} tokens, "
          f"spec_decode={len(spec_tokens)} tokens")
    print(f"{'='*70}")

    for i in range(min_len):
        v, s = vanilla_tokens[i], spec_tokens[i]
        if v != s:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = i
            v_str = repr(tokenizer.decode([v]))
            s_str = repr(tokenizer.decode([s]))
            print(f"  MISMATCH at position {i}: "
                  f"vanilla={v} {v_str}  vs  spec={s} {s_str}")

    if len(vanilla_tokens) != len(spec_tokens):
        print(f"  LENGTH DIFF: vanilla={len(vanilla_tokens)}, spec={len(spec_tokens)}")

    passed = (mismatches == 0 and len(vanilla_tokens) == len(spec_tokens))

    if passed:
        print("  ✅ PERFECT MATCH — all tokens identical!")
    else:
        print(f"\n  ❌ {mismatches} mismatches"
              + (f", length diff={len(spec_tokens)-len(vanilla_tokens)}" if len(vanilla_tokens) != len(spec_tokens) else "")
              + (f" (first mismatch at pos {first_mismatch})" if first_mismatch is not None else ""))

    print(f"{'='*70}")

    v_text = tokenizer.decode(vanilla_tokens, skip_special_tokens=True)
    s_text = tokenizer.decode(spec_tokens, skip_special_tokens=True)
    print(f"\n--- Vanilla ---\n{v_text}")
    print(f"\n--- Spec decode ---\n{s_text}\n")

    return passed


# ============================================================================
# Main
# ============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"Loading target: {args.target_model}")
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=dtype, device_map=args.device
    ).eval()

    print(f"Loading draft:  {args.draft_model}")
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, torch_dtype=dtype, device_map=args.device
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    prompts = [
        "What is 2 + 2?",
        "The capital of France is",
        "Explain speculative decoding in one sentence.",
        "List the first 5 prime numbers:",
        "def fibonacci(n):",
    ]

    all_passed = True
    for i, prompt in enumerate(prompts):
        print(f"\n{'#'*70}")
        print(f"TEST {i+1}/{len(prompts)}: {prompt!r}")
        print(f"{'#'*70}")

        print("  Running vanilla greedy decode...")
        vanilla_tokens = vanilla_greedy_decode(
            target_model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens, device=device,
        )

        print("  Running tree speculative decode...")
        spec_tokens = spec_decode_get_tokens(
            target_model, draft_model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            topk=args.topk, max_depth=args.max_depth,
            device=device, model_dtype=dtype,
        )

        passed = compare_outputs(vanilla_tokens, spec_tokens, tokenizer)
        if not passed:
            all_passed = False

    print(f"\n{'='*70}")
    if all_passed:
        print("🎉 ALL TESTS PASSED — spec decode is lossless!")
    else:
        print("⚠️  SOME TESTS FAILED — check mismatches above")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()