#!/usr/bin/env python3
"""
Verify SpecExecBase with forward-debugging for attention masks / positions.

- Adds a wrapper around draft/target engine.forward to print attention_mask/position_ids/cache_position/past stats.
- Keeps greedy mode (temperature=0) by default.
- Usage example:
  python misc3/verify_specexec_deepseek_debug_forward.py \
    --draft-model "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --target-model "deepseek-ai/DeepSeek-V2-Lite" \
    --offload --ds-off-type v4 --device-size 64 \
    --max-budget 4 --max-beam-len 8 --max-n-beams 32 --max-branch-width 16 \
    --debug-forward
"""

import os
import sys
# ensure repository root is in sys.path to avoid import errors
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import logging
import types
from typing import List, Any

import torch
import transformers

# import run_exp factory
import run_exp

# ensure run_exp.logger exists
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

# inject minimal args if missing
if not hasattr(run_exp, "args") or not isinstance(run_exp.args, (dict, object)):
    run_exp.args = types.SimpleNamespace(tree_max_len=4096, device="cuda:0", max_new_tokens=32, max_budget="16", max_branch_width="32", offload=False)

# import create_spec_generator
try:
    from run_exp import create_spec_generator
except Exception as e:
    print("ERROR: failed to import create_spec_generator from run_exp.py:", e)
    raise

# -------------------------
# Debug wrapper helpers
# -------------------------
def _get_shape(x: Any):
    try:
        if x is None:
            return None
        if hasattr(x, "shape"):
            return tuple(x.shape)
        if isinstance(x, (list, tuple)):
            return [ _get_shape(xx) for xx in x ]
        return str(type(x))
    except Exception:
        return "<?>"

def _kv_seq_len(past):
    """Try to read kv sequence length from past_key_values-like structure."""
    try:
        if past is None:
            return 0
        # typical HF past_key_values: tuple(layers) of tuples (k,v) where k shape (batch, heads, seq, head_dim)
        first = past[0]
        if first is None:
            return 0
        # first may be (k,v)
        k = first[0] if isinstance(first, (list, tuple)) else first
        if hasattr(k, "shape") and len(k.shape) >= 3:
            return int(k.shape[2])
        return 0
    except Exception:
        return -1

def _summarize_mask(tensor, max_elems=20):
    try:
        if tensor is None:
            return None
        t = tensor.detach().cpu()
        # print dtype, min, max, shape, and first few flattened elements
        info = {
            "dtype": str(t.dtype),
            "shape": tuple(t.shape),
        }
        try:
            info["min"] = float(t.min().item())
            info["max"] = float(t.max().item())
        except Exception:
            info["min"] = None
            info["max"] = None
        flat = t.view(-1)[:max_elems].tolist()
        info["sample_flat_first"] = flat
        return info
    except Exception as e:
        return {"error": f"failed summarizing mask: {e}"}

def wrap_engine_forward_with_debug(engine, label: str):
    """
    Replace engine.forward with a wrapper that prints debug info about
    input_ids, attention_mask, position_ids, cache_position, past_key_values.
    """
    if not hasattr(engine, "forward"):
        return

    orig_forward = engine.forward
    call_counter = {"n": 0}

    def wrapped_forward(*args, **kwargs):
        call_counter["n"] += 1
        n = call_counter["n"]
        try:
            # attempt to extract common named args from kwargs first, else positional
            input_ids = kwargs.get("input_ids", args[0] if len(args) >= 1 else None)
            attention_mask = kwargs.get("attention_mask", None)
            position_ids = kwargs.get("position_ids", None)
            # cache_position, storage_ids or cache-related names
            cache_position = kwargs.get("cache_position", kwargs.get("storage_ids", None))
            past = kwargs.get("past_key_values", kwargs.get("past", kwargs.get("past_key_value", None)))

            # Print summary line
            print(f"[DEBUG {label} forward #{n}] input_ids.shape={_get_shape(input_ids)}, "
                  f"attention_mask.shape={_get_shape(attention_mask)}, position_ids.shape={_get_shape(position_ids)}, "
                  f"cache_position.shape={_get_shape(cache_position)}, kv_seq_len={_kv_seq_len(past)}")

            # attention mask summary
            if attention_mask is not None:
                s = _summarize_mask(attention_mask, max_elems=20)
                print(f"  attention_mask summary: dtype={s.get('dtype')}, shape={s.get('shape')}, min={s.get('min')}, max={s.get('max')}, sample_flat_first={s.get('sample_flat_first')}")
            # position ids sample
            if position_ids is not None:
                try:
                    pid = position_ids.detach().cpu()
                    sample_pid = pid.view(-1)[:20].tolist()
                    print(f"  position_ids sample (first20 flat)={sample_pid}")
                except Exception as e:
                    print("  failed to inspect position_ids:", e)
            # cache_position sample
            if cache_position is not None:
                try:
                    cp = cache_position.detach().cpu() if hasattr(cache_position, "detach") else cache_position
                    # if tensor
                    if hasattr(cp, "tolist"):
                        cl = cp.tolist()
                    else:
                        cl = str(cp)
                    print(f"  cache_position sample (first 20)={cl if isinstance(cl, list) else cl}")
                except Exception as e:
                    print("  failed to inspect cache_position:", e)
        except Exception as e:
            print(f"[DEBUG {label}] error while extracting forward args: {e}")

        # call original forward
        out = orig_forward(*args, **kwargs)
        # If original returns a model output or logits, optionally inspect shapes
        try:
            if hasattr(out, "logits"):
                logits = out.logits
                print(f"[DEBUG {label} forward #{n}] -> logits.shape={_get_shape(logits)}")
            else:
                # sometimes engine.forward returns tensor logits directly
                print(f"[DEBUG {label} forward #{n}] -> return shape={_get_shape(out)}")
        except Exception:
            pass
        return out

    engine.forward = wrapped_forward

# -------------------------
# Existing helpers from previous verify script
# -------------------------
def compare_token_lists(vanilla_ids: List[int], spec_ids: List[int], tokenizer):
    min_len = min(len(vanilla_ids), len(spec_ids))
    mismatches = 0
    first_mismatch = None
    for i in range(min_len):
        if vanilla_ids[i] != spec_ids[i]:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = i
            v_str = tokenizer.decode([vanilla_ids[i]], skip_special_tokens=True)
            s_str = tokenizer.decode([spec_ids[i]], skip_special_tokens=True)
            print(f"  MISMATCH at pos {i}: vanilla_id={vanilla_ids[i]} ({v_str!r})  spec_id={spec_ids[i]} ({s_str!r})")
    if len(vanilla_ids) != len(spec_ids):
        print(f"  LENGTH DIFF: vanilla_len={len(vanilla_ids)}, spec_len={len(spec_ids)}")
    passed = (mismatches == 0 and len(vanilla_ids) == len(spec_ids))
    return passed, mismatches, first_mismatch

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

def run_specexec_generate(spec_generator, prompt: str, max_new_tokens: int, gen_kwargs):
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
    parser = argparse.ArgumentParser(description="Verify SpecExecBase with debug-forward for DeepSeek attention masks.")
    parser.add_argument("--draft-model", type=str, required=True)
    parser.add_argument("--target-model", type=str, required=True)
    parser.add_argument("--draft-engine-class", type=str, default="regular")
    parser.add_argument("--gen-type", type=str, default="SpecExecBase")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--ds-off-type", type=str, default="v4")
    parser.add_argument("--device-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--max-budget", type=int, default=4)
    parser.add_argument("--max-beam-len", type=int, default=8)
    parser.add_argument("--max-n-beams", type=int, default=32)
    parser.add_argument("--max-branch-width", type=int, default=16)
    parser.add_argument("--min-log-prob", type=float, default=-15.0)
    parser.add_argument("--decay-factor", type=float, default=0.95)
    # Force greedy by default
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--draft-temperature", type=float, default=0.0)
    parser.add_argument("--prompt", type=str, default="What is a Dyson Sphere?")
    parser.add_argument("--prompts-file", type=str, default=None)
    parser.add_argument("--n-tests", type=int, default=1)
    parser.add_argument("--debug-forward", action="store_true", help="wrap engine.forward with debug prints")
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

    # If requested, wrap the draft / target engine forwards for debugging
    if args.debug_forward:
        try:
            print("Attaching forward debug wrappers to draft and target engines ...")
            wrap_engine_forward_with_debug(spec_gen.draft_engine, label="DRAFT")
            wrap_engine_forward_with_debug(spec_gen.target_engine, label="TARGET")
        except Exception as e:
            print("Failed to attach debug wrappers:", e)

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

    # generation kwargs forwarded to SpecExecBase.generate (ensure greedy)
    gen_kwargs = dict(
        max_budget=args.max_budget,
        max_beam_len=args.max_beam_len,
        max_n_beams=args.max_n_beams,
        max_branch_width=args.max_branch_width,
        min_log_prob=args.min_log_prob,
        decay_factor=args.decay_factor,
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        draft_temperature=float(args.draft_temperature),
    )

    overall_ok = True
    for i, prompt in enumerate(prompts):
        print("\n" + "=" * 80)
        print(f"TEST {i+1}/{len(prompts)}  prompt: {prompt!r}")
        print("=" * 80)

        # vanilla greedy
        vanilla_ids = run_vanilla_greedy(spec_gen.target_engine.model, tokenizer, prompt, args.max_new_tokens)

        # specexec generate (with debug wrappers active if requested)
        spec_ids, elapsed = run_specexec_generate(spec_gen, prompt, args.max_new_tokens, gen_kwargs)

        print(f"Vanilla generated {len(vanilla_ids)} tokens; SpecExecBase generated {len(spec_ids)} tokens (elapsed {elapsed:.3f}s)")

        passed, mismatches, first_mismatch = compare_token_lists(vanilla_ids, spec_ids, tokenizer)
        if passed:
            print("  ✅ MATCH")
        else:
            overall_ok = False
            print(f"  ❌ MISMATCHES: {mismatches}, first_mismatch={first_mismatch}")
            print("\n--- Vanilla decoded ---\n", tokenizer.decode(vanilla_ids, skip_special_tokens=True))
            print("\n--- SpecExec decoded ---\n", tokenizer.decode(spec_ids, skip_special_tokens=True))

        # Try to print some summary stats if available (non-fatal)
        try:
            if hasattr(spec_gen, "summary"):
                print("\nSpecExec summary keys:", list(spec_gen.summary.keys()))
                for k in ("tree_w", "tree_h", "tree_size", "prompt_len", "new_tokens", "draft_iters"):
                    if k in spec_gen.summary:
                        print(f"  {k}: {spec_gen.summary.get(k)}")
        except Exception:
            pass

        sys.stdout.flush()

    print("\n" + "=" * 80)
    if overall_ok:
        print("ALL TESTS PASSED: SpecExecBase outputs equal vanilla greedy for all prompts.")
    else:
        print("SOME TESTS FAILED: See above mismatch details.")
    print("=" * 80)

if __name__ == "__main__":
    main()