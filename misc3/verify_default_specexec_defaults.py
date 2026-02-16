#!/usr/bin/env python3
"""
misc3/verify_default_specexec_defaults.py

Verify SpecExecBase correctness under the repo's default configuration:
- draft: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- target: meta-llama/Llama-2-7b-chat-hf
- temperature = 0 (greedy)

The script compares token-by-token outputs from:
  - vanilla greedy generate() on the target model
  - SpecExecBase.generate(...) (specexec)

Place this file in the repository root under misc3/ and run from repo root.

Example:
  python misc3/verify_default_specexec_defaults.py \
    --offload --ds-off-type v4 --device-size 64

Quick tests:
  - to speed up development you can override models with smaller ones using
    --draft-model and --target-model arguments.
"""

import os
import sys
# ensure repository root is in sys.path to avoid import errors
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import logging
import types
from typing import List

import torch
import transformers

# Import run_exp (the repo's experiment launcher/factory)
import run_exp

# Ensure run_exp has a logger (prefer repo logger if available)
try:
    import specdec.utils as _sxutils  # type: ignore
    run_exp.logger = _sxutils.get_logger()
except Exception:
    l = logging.getLogger("run_exp")
    if not l.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
        l.addHandler(handler)
    l.setLevel(logging.INFO)
    run_exp.logger = l

# Inject a minimal `args` namespace expected by create_spec_generator if missing
if not hasattr(run_exp, "args") or not isinstance(run_exp.args, (dict, object)):
    minimal_args = types.SimpleNamespace(
        tree_max_len=4096,
        device="cuda:0",
        max_new_tokens=32,
        max_budget="16",
        max_branch_width="32",
        offload=False,
    )
    run_exp.args = minimal_args

# Import factory
try:
    from run_exp import create_spec_generator
except Exception as e:
    print("ERROR: failed to import create_spec_generator from run_exp.py:", e)
    raise

# -------------------------
# Helpers
# -------------------------
def compare_token_lists(vanilla_ids: List[int], spec_ids: List[int], tokenizer):
    min_len = min(len(vanilla_ids), len(spec_ids))
    mismatches = 0
    first_mismatch = None
    for i in range(min_len):
        v = vanilla_ids[i]
        s = spec_ids[i]
        if v != s:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = i
            v_str = tokenizer.decode([v], skip_special_tokens=True)
            s_str = tokenizer.decode([s], skip_special_tokens=True)
            print(f"  MISMATCH at pos {i}: vanilla_id={v} ({v_str!r})  spec_id={s} ({s_str!r})")
    if len(vanilla_ids) != len(spec_ids):
        print(f"  LENGTH DIFF: vanilla_len={len(vanilla_ids)}, spec_len={len(spec_ids)}")
    passed = (mismatches == 0 and len(vanilla_ids) == len(spec_ids))
    return passed, mismatches, first_mismatch

def run_vanilla_greedy(target_model, tokenizer, prompt: str, max_new_tokens: int):
    """
    Use target_model.generate for greedy generation.
    Returns generated token ids (excluding prompt tokens).
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = next(target_model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    gen_cfg = transformers.GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
    )
    with torch.inference_mode():
        out = target_model.generate(**inputs, generation_config=gen_cfg)
    out_ids = out[0].tolist()
    prompt_ids = tokenizer.encode(prompt)
    if len(out_ids) >= len(prompt_ids) and out_ids[: len(prompt_ids)] == prompt_ids:
        gen_ids = out_ids[len(prompt_ids):]
    else:
        gen_ids = out_ids[-max_new_tokens:]
    return gen_ids

def run_specexec_generate(spec_generator, prompt: str, max_new_tokens: int, gen_kwargs):
    """
    Run SpecExecBase.generate and return generated token ids (excluding prompt tokens).
    gen_kwargs: dict forwarded to generate()
    """
    tokenizer = spec_generator.tokenizer
    prompt_ids = tokenizer.encode(prompt)
    orig_len = len(prompt_ids)

    t0 = time.perf_counter()
    returned_prefix = spec_generator.generate(prompt, max_new_tokens=max_new_tokens, **gen_kwargs)
    t1 = time.perf_counter()

    if isinstance(returned_prefix, (list, tuple)):
        prefix_list = list(returned_prefix)
    elif hasattr(returned_prefix, "tolist"):
        prefix_list = returned_prefix.tolist()
    else:
        raise RuntimeError("Unexpected return type from spec_generator.generate()")

    if len(prefix_list) >= orig_len:
        gen_ids = prefix_list[orig_len : orig_len + max_new_tokens]
    else:
        gen_ids = []

    return gen_ids, (t1 - t0)

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Verify SpecExecBase defaults (TinyLlama + Llama-2) with greedy decoding.")
    parser.add_argument("--draft-model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--target-model", type=str, default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--draft-engine-class", type=str, default="regular")
    parser.add_argument("--gen-type", type=str, default="SpecExecBase")
    parser.add_argument("--offload", action="store_true", help="enable offload when loading target (useful for large models)")
    parser.add_argument("--ds-off-type", type=str, default="v4", help="offload variant (if offload enabled)")
    parser.add_argument("--device-size", type=int, default=2, help="device size for offload loader")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    # Required/Recommended generation kwargs for SpecExecBase.grow_tree / reset_engines
    parser.add_argument("--max-budget", type=int, default=4, help="token budget")
    parser.add_argument("--max-beam-len", type=int, default=8, help="max beam length for tree growth")
    parser.add_argument("--max-n-beams", type=int, default=32, help="max n beams")
    parser.add_argument("--max-branch-width", type=int, default=16, help="max branch width")
    parser.add_argument("--min-log-prob", type=float, default=-15.0)
    parser.add_argument("--decay-factor", type=float, default=0.95)
    # Force greedy by default
    parser.add_argument("--temperature", type=float, default=0.0, help="set 0 for greedy")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--draft-temperature", type=float, default=0.0, help="set 0 for greedy draft")
    parser.add_argument("--prompt", type=str, default="What is a Dyson Sphere?")
    parser.add_argument("--prompts-file", type=str, default=None)
    parser.add_argument("--n-tests", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # create spec generator
    print("Creating spec generator (this will load models) ...")
    spec_gen = create_spec_generator(
        model_name_0=args.draft_model,
        model_name_1=args.target_model,
        draft_engine_class=args.draft_engine_class,
        gen_type=args.gen_type,
        offload=args.offload,
        ds_off_type=args.ds_off_type,
        device_size=args.device_size,
        check_tokenizer=False,
    )

    # build prompts
    if args.prompt:
        prompts = [args.prompt]
    elif args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        prompts = lines[: args.n_tests]
    else:
        prompts = ["What is a Dyson Sphere?"][: args.n_tests]

    tokenizer = spec_gen.tokenizer

    # generation kwargs forwarded to SpecExecBase.generate
    gen_kwargs = dict(
        max_budget=args.max_budget,
        max_beam_len=args.max_beam_len,
        max_n_beams=args.max_n_beams,
        max_branch_width=args.max_branch_width,
        min_log_prob=args.min_log_prob,
        decay_factor=args.decay_factor,
        temperature=args.temperature,
        top_p=args.top_p,
        draft_temperature=args.draft_temperature,
    )

    overall_ok = True
    for i, prompt in enumerate(prompts):
        print("\n" + "=" * 80)
        print(f"TEST {i+1}/{len(prompts)}  prompt: {prompt!r}")
        print("=" * 80)

        # vanilla greedy on the target model
        try:
            vanilla_ids = run_vanilla_greedy(spec_gen.target_engine.model, tokenizer, prompt, args.max_new_tokens)
        except Exception as e:
            print(f"[ERROR] vanilla greedy generation failed: {e}")
            raise

        # specexec generate (passes required kwargs, forcing greedy)
        try:
            spec_ids, elapsed = run_specexec_generate(spec_gen, prompt, args.max_new_tokens, gen_kwargs)
        except Exception as e:
            print(f"[ERROR] spec_generator.generate() failed: {e}")
            raise

        print(f"Vanilla generated {len(vanilla_ids)} tokens; SpecExecBase generated {len(spec_ids)} tokens (elapsed {elapsed:.3f}s)")

        passed, mismatches, first_mismatch = compare_token_lists(vanilla_ids, spec_ids, tokenizer)
        if passed:
            print("  ✅ MATCH: SpecExecBase output matches vanilla greedy exactly (tokens & length).")
        else:
            overall_ok = False
            print(f"  ❌ MISMATCHES: {mismatches}, first_mismatch={first_mismatch}")
            v_text = tokenizer.decode(vanilla_ids, skip_special_tokens=True)
            s_text = tokenizer.decode(spec_ids, skip_special_tokens=True)
            print("\n--- Vanilla decoded ---\n", v_text)
            print("\n--- SpecExec decoded ---\n", s_text)
            print("\nVanilla ids (first 80):", vanilla_ids[:80])
            print("SpecExec ids (first 80):", spec_ids[:80])

        # If SpecExecBase stores summary/stats, print a few helpful fields (non-fatal)
        try:
            if hasattr(spec_gen, "summary"):
                print("\nSpecExec summary keys:", list(spec_gen.summary.keys()))
                for k in ("tree_w", "tree_h", "tree_size", "prompt_len", "new_tokens", "draft_iters"):
                    if k in spec_gen.summary:
                        print(f"  {k}: {spec_gen.summary.get(k)}")
        except Exception:
            pass

        # flush
        sys.stdout.flush()

    print("\n" + "=" * 80)
    if overall_ok:
        print("ALL TESTS PASSED: SpecExecBase outputs equal vanilla greedy for all prompts.")
    else:
        print("SOME TESTS FAILED: See above mismatch details.")
    print("=" * 80)

if __name__ == "__main__":
    main()