#!/usr/bin/env python3
"""
Verify SpecExecBase behavior when temperature != 0.

- Loads SpecExec generator (create_spec_generator from run_exp).
- Runs vanilla greedy (temperature=0) on target model once as reference.
- Runs SpecExec.generate(...) with given temperature / draft_temperature, repeated N times.
- Reports token-level mismatches and summary statistics.

Usage example:
  # Single run with sampling (temperature 0.6)
  python misc3/verify_specexec_temperature_experiment.py \
    --draft-model "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
    --target-model "meta-llama/Llama-2-7b-chat-hf" \
    --temperature 0.6 --draft-temperature 0.6 --repeats 3 \
    --offload --ds-off-type v4 --device-size 64

Quick local test with defaults (no offload; may be OOM depending on your hardware):
  python misc3/verify_specexec_temperature_experiment.py --repeats 2

"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import logging
import types
import random
from typing import List

import numpy as np
import torch
import transformers

import run_exp

# ensure run_exp.logger exists
try:
    import specdec.utils as _sxutils  # type: ignore
    run_exp.logger = _sxutils.get_logger()
    set_seed_fn = getattr(_sxutils, "set_seed", None)
except Exception:
    l = logging.getLogger("run_exp")
    if not l.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
        l.addHandler(handler)
    l.setLevel(logging.INFO)
    run_exp.logger = l
    set_seed_fn = None

# inject minimal args if needed
if not hasattr(run_exp, "args") or not isinstance(run_exp.args, (dict, object)):
    run_exp.args = types.SimpleNamespace(tree_max_len=4096, device="cuda:0", max_new_tokens=32, max_budget="16", max_branch_width="32", offload=False)

try:
    from run_exp import create_spec_generator
except Exception as e:
    print("ERROR importing create_spec_generator:", e)
    raise

def compare_token_lists(vanilla_ids: List[int], spec_ids: List[int], tokenizer):
    min_len = min(len(vanilla_ids), len(spec_ids))
    mismatches = 0
    first_mismatch = None
    for i in range(min_len):
        if vanilla_ids[i] != spec_ids[i]:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = i
    if len(vanilla_ids) != len(spec_ids):
        # count length diff as mismatches (optional)
        mismatches += abs(len(vanilla_ids) - len(spec_ids))
    return mismatches, first_mismatch

def run_vanilla_greedy(target_model, tokenizer, prompt: str, max_new_tokens: int):
    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = next(target_model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    gen_cfg = transformers.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0)
    with torch.inference_mode():
        out = target_model.generate(**inputs, generation_config=gen_cfg)
    out_ids = out[0].tolist()
    prompt_ids = tokenizer.encode(prompt)
    if len(out_ids) >= len(prompt_ids) and out_ids[: len(prompt_ids)] == prompt_ids:
        gen_ids = out_ids[len(prompt_ids):]
    else:
        gen_ids = out_ids[-max_new_tokens:]
    return gen_ids

def run_specexec_generate(spec_gen, prompt: str, max_new_tokens: int, gen_kwargs):
    tokenizer = spec_gen.tokenizer
    prompt_ids = tokenizer.encode(prompt)
    orig_len = len(prompt_ids)
    t0 = time.time()
    returned_prefix = spec_gen.generate(prompt, max_new_tokens=max_new_tokens, **gen_kwargs)
    t1 = time.time()
    if isinstance(returned_prefix, (list, tuple)):
        prefix_list = list(returned_prefix)
    elif hasattr(returned_prefix, "tolist"):
        prefix_list = returned_prefix.tolist()
    else:
        raise RuntimeError("Unexpected return type from spec_gen.generate()")
    if len(prefix_list) >= orig_len:
        gen_ids = prefix_list[orig_len : orig_len + max_new_tokens]
    else:
        gen_ids = []
    return gen_ids, (t1 - t0)

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if set_seed_fn:
        try:
            set_seed_fn(seed)
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft-model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--target-model", type=str, default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--draft-engine-class", type=str, default="regular")
    parser.add_argument("--gen-type", type=str, default="SpecExecBase")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--ds-off-type", type=str, default="v4")
    parser.add_argument("--device-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--prompt", type=str, default="What is a Dyson Sphere?")
    parser.add_argument("--repeats", type=int, default=3, help="number of repeated specexec runs with sampling")
    parser.add_argument("--temperature", type=float, default=0.6, help="temperature passed to specexec (sampling)")
    parser.add_argument("--draft-temperature", type=float, default=None, help="draft model temperature (if None, uses --temperature)")
    parser.add_argument("--seed", type=int, default=42, help="base seed; each repeat will use seed+iter")
    parser.add_argument("--max-budget", type=int, default=4)
    parser.add_argument("--max-beam-len", type=int, default=8)
    parser.add_argument("--max-n-beams", type=int, default=32)
    parser.add_argument("--max-branch-width", type=int, default=16)
    args = parser.parse_args()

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

    tokenizer = spec_gen.tokenizer

    print("Running vanilla greedy once (reference)...")
    vanilla_ids = run_vanilla_greedy(spec_gen.target_engine.model, tokenizer, args.prompt, args.max_new_tokens)
    print(f"Vanilla produced {len(vanilla_ids)} tokens.")

    temp = float(args.temperature)
    draft_temp = args.draft_temperature if args.draft_temperature is not None else temp

    stats = {"repeats": args.repeats, "temp": temp, "draft_temp": draft_temp, "mismatch_counts": []}

    for i in range(args.repeats):
        seed = args.seed + i
        print(f"\n---- Repeat {i+1}/{args.repeats}, seed={seed} ----")
        set_global_seed(seed)

        gen_kwargs = dict(
            max_budget=args.max_budget,
            max_beam_len=args.max_beam_len,
            max_n_beams=args.max_n_beams,
            max_branch_width=args.max_branch_width,
            min_log_prob=-15.0,
            decay_factor=0.95,
            temperature=temp,
            top_p=1.0,
            draft_temperature=draft_temp,
        )

        spec_ids, elapsed = run_specexec_generate(spec_gen, args.prompt, args.max_new_tokens, gen_kwargs)
        mismatches, first_mismatch = compare_token_lists(vanilla_ids, spec_ids, tokenizer)
        stats["mismatch_counts"].append(mismatches)
        print(f"SpecExec run produced {len(spec_ids)} tokens (elapsed {elapsed:.3f}s), mismatches={mismatches}, first_mismatch={first_mismatch}")
        print("SpecExec decoded (first 200 chars):")
        print(tokenizer.decode(spec_ids, skip_special_tokens=True)[:200].replace("\n","\\n"))

    print("\n=== Summary ===")
    print(f"Vanilla length: {len(vanilla_ids)}")
    print("Mismatch counts per repeat:", stats["mismatch_counts"])
    print("Mean mismatches:", float(np.mean(stats["mismatch_counts"])) )
    print("Std mismatches:", float(np.std(stats["mismatch_counts"])) )
    print("================")

if __name__ == '__main__':
    main()