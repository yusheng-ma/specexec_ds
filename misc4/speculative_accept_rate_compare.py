#!/usr/bin/env python3
"""
Compare accept rates for linear speculative decoding (min(1, p/q) rule)
between two model pairs and two temperatures.

Pairs tested:
  - TechxGenus/DeepSeek-V2-Lite-AWQ  -> deepseek-ai/DeepSeek-V2-Lite
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 -> meta-llama/Llama-2-7b-chat-hf

Usage example:
  pip install torch transformers accelerate
  python speculative_accept_rate_compare.py --prompt "Write a short paragraph about speculative decoding." \
      --gamma 5 --max-new-tokens 60 --n-seeds 3

Notes:
- Default device_map="auto" (transformers will place model parts across devices).
  If you want to force CPU testing (slow), pass --device-map cpu.
- The script focuses on accept_rate measurement (prints per-run and mean/std).
"""
from __future__ import annotations
import argparse
import time
import statistics
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional, Tuple, List

EPS = 1e-12

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str,
                   default="Write a short, friendly paragraph about speculative decoding.",
                   help="Prompt to use for generation.")
    p.add_argument("--gamma", type=int, default=5, help="Draft generates up to gamma tokens per step.")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--n-seeds", type=int, default=3, help="Number of different seeds to average over.")
    p.add_argument("--seed-start", type=int, default=42, help="First seed; subsequent seeds are seed_start + i.")
    p.add_argument("--device-map", type=str, default="auto",
                   help="device_map for transformers.from_pretrained (default auto). Use 'cpu' to force CPU.")
    p.add_argument("--draft-torch-dtype", type=str, default="", help="Optional: fp16 or bf16 or empty.")
    p.add_argument("--target-torch-dtype", type=str, default="", help="Optional: fp16 or bf16 or empty.")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()

def resolve_dtype(s: str):
    if not s:
        return None
    s = s.lower()
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unknown dtype string: {s}")

def clone_kv(pkv):
    if pkv is None:
        return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)

def kv_seq_len(pkv):
    if pkv is None or len(pkv) == 0:
        return 0
    return pkv[0][0].shape[2]

@torch.no_grad()
def prefill(model, input_ids: torch.Tensor, device):
    out = model(input_ids=input_ids.to(device), use_cache=True, return_dict=True)
    return out.logits, out.past_key_values

@torch.no_grad()
def decode_one(model, token_id: int, past, device):
    inp = torch.tensor([[token_id]], device=device)
    out = model(input_ids=inp, past_key_values=past, use_cache=True, return_dict=True)
    return out.logits, out.past_key_values

@torch.no_grad()
def verify_batch(model, tokens_tensor: torch.Tensor, past, device):
    out = model(input_ids=tokens_tensor.to(device), past_key_values=past, use_cache=True, return_dict=True)
    return out.logits  # shape [1, gamma, vocab] or [1, seq, vocab]

def make_dist_from_logits(logits, temperature: float):
    # handle [1,1,vocab] or [1,vocab] etc.
    if logits.dim() == 3:
        l = logits[0, -1, :]
    elif logits.dim() == 2:
        l = logits[0]
    else:
        l = logits
    if temperature <= 1e-6:
        d = torch.zeros_like(l)
        d[l.argmax()] = 1.0
        return d
    return F.softmax(l / temperature, dim=-1)

def sample_from_dist(dist: torch.Tensor, temperature: float):
    if temperature <= 1e-6:
        return int(dist.argmax().item())
    return int(torch.multinomial(dist, 1).item())

class LinearSpecDecoder:
    def __init__(self, target_model, draft_model, tokenizer, gamma=5, temperature=0.0,
                 target_device=None, draft_device=None):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.gamma = gamma
        self.temp = temperature
        self.t_dev = target_device or next(self.target.parameters()).device
        self.d_dev = draft_device or next(self.draft.parameters()).device

    @torch.no_grad()
    def step(self, d_past, t_past, d_last_logits, t_last_logits):
        # snapshots
        snap_d = clone_kv(d_past)
        snap_t = clone_kv(t_past)

        # 1) draft generates up to gamma tokens sequentially using its cache
        draft_tokens = []
        draft_dists = []
        cur_past = d_past
        cur_logits = d_last_logits
        for i in range(self.gamma):
            d_dist = make_dist_from_logits(cur_logits, self.temp)
            tok = sample_from_dist(d_dist, self.temp)
            draft_tokens.append(int(tok))
            draft_dists.append(d_dist.cpu())
            cur_logits, cur_past = decode_one(self.draft, tok, cur_past, self.d_dev)

        # 2) target verifies the draft sequence in one forward pass
        tokens_tensor = torch.tensor([draft_tokens], device=self.t_dev)
        v_logits = verify_batch(self.target, tokens_tensor, t_past, self.t_dev)  # [1, gamma, vocab]

        accepted = []
        n_accept = 0
        tot_props = 0

        for i in range(len(draft_tokens)):
            d_tok = draft_tokens[i]
            if i == 0:
                t_dist = make_dist_from_logits(t_last_logits, self.temp).to(self.t_dev)
            else:
                t_dist = make_dist_from_logits(v_logits[:, i-1:i, :], self.temp).to(self.t_dev)
            d_dist = draft_dists[i].to(self.t_dev)

            p = float(t_dist[d_tok].item())
            q = float(d_dist[d_tok].item())

            tot_props += 1
            if self.temp <= 1e-6:
                ok = (d_tok == int(t_dist.argmax().item()))
            else:
                ap = 1.0 if q < 1e-12 else min(1.0, p / (q + 1e-12))
                ok = (torch.rand(1).item() < ap)

            if ok:
                accepted.append(d_tok)
                n_accept += 1
            else:
                # rejection: sample replacement from corrected target dist
                ap_v = min(1.0, p / (q + 1e-12)) if q > 1e-12 else 1.0
                res = t_dist - d_dist.to(self.t_dev) * ap_v
                res = torch.clamp(res, min=0.0)
                if res.sum() < 1e-12:
                    res = t_dist
                res = res / (res.sum() + EPS)
                rep_tok = int(torch.multinomial(res, 1).item())
                accepted.append(rep_tok)
                # classical linear algorithm stops at first rejection
                break

        # bonus token if all draft tokens accepted -> sample from v_logits last extra if exists
        if n_accept == len(draft_tokens):
            # some implementations expect v_logits to include a bonus (we can sample from last frame)
            try:
                bonus_logits = v_logits[:, -1:, :]
                bonus_dist = make_dist_from_logits(bonus_logits, self.temp).to(self.t_dev)
                bonus_tok = sample_from_dist(bonus_dist, self.temp)
                accepted.append(bonus_tok)
            except Exception:
                pass

        # rebuild pasts from snapshots by forwarding accepted tokens sequentially from snapshots
        # For draft:
        new_d_past = snap_d
        new_t_past = snap_t
        new_d_logits = d_last_logits
        new_t_logits = t_last_logits
        pos = kv_seq_len(snap_d)  # absolute position where accepted tokens start
        for tk in accepted:
            # advance draft
            new_d_logits, new_d_past = decode_one(self.draft, int(tk), new_d_past, self.d_dev)
            # advance target
            new_t_logits, new_t_past = decode_one(self.target, int(tk), new_t_past, self.t_dev)
            pos += 1

        return accepted, n_accept, tot_props, new_d_past, new_t_past, new_d_logits, new_t_logits

    @torch.no_grad()
    def generate_and_measure(self, prompt: str, max_new_tokens: int, eos_token_id: Optional[int] = None,
                             verbose: bool = False) -> Tuple[str, dict]:
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]

        d_logits, d_past = prefill(self.draft, input_ids, self.d_dev)
        t_logits, t_past = prefill(self.target, input_ids, self.t_dev)

        d_last_logits = d_logits[:, -1:, :]
        t_last_logits = t_logits[:, -1:, :]

        tokens = input_ids[0].tolist()
        tot_acc = 0
        tot_prop = 0
        tot_gen = 0
        steps = 0
        t0 = time.time()

        while tot_gen < max_new_tokens:
            accepted, n_accept, props, d_past, t_past, d_last_logits, t_last_logits = \
                self.step(d_past, t_past, d_last_logits, t_last_logits)

            tot_acc += n_accept
            tot_prop += props

            # cut accepted to not exceed remaining tokens
            # remove any tokens beyond max_new_tokens (not strictly necessary for accept rate)
            remaining = max_new_tokens - tot_gen
            accepted = accepted[:remaining]
            tokens.extend(accepted)
            tot_gen += len(accepted)
            steps += 1

            if verbose and steps % 3 == 0:
                rate = tot_acc / max(tot_prop, 1)
                elapsed = time.time() - t0
                speed = tot_gen / max(elapsed, 1e-6)
                print(f"[step {steps}] accepted={n_accept}/{len(accepted)} cumulative_rate={rate:.3f} tokens={tot_gen} speed={speed:.1f} tok/s")

            # stop if EOS present
            if eos_token_id is not None and (eos_token_id in accepted):
                break

            # safety
            if len(accepted) == 0:
                break

        gen = tokens[plen:plen + tot_gen]
        text = self.tok.decode(gen, skip_special_tokens=True)
        dt = time.time() - t0
        return text, {
            "accept_rate": tot_acc / max(tot_prop, 1) if tot_prop > 0 else 0.0,
            "total_generated_tokens": tot_gen,
            "steps": steps,
            "time_seconds": dt,
            "tokens_per_second": tot_gen / max(dt, 1e-6),
            "token_ids": torch.tensor(gen),
            "gamma": self.gamma,
            "temperature": self.temp,
        }

def load_model(model_name: str, device_map: str, torch_dtype):
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device_map, torch_dtype=torch_dtype, trust_remote_code=True)
    return model

def load_tokenizer(tokenizer_name: str):
    return AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

def run_one_pair(draft_name: str, target_name: str, prompt: str, gamma: int, temp: float,
                 max_new_tokens: int, seed: int, device_map: str, draft_dtype: Optional[torch.dtype],
                 target_dtype: Optional[torch.dtype], verbose: bool = False):
    print("\n" + "="*70)
    print(f"RUN: draft={draft_name}  target={target_name}  temp={temp}  seed={seed}")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Load tokenizer from target (to decode)
    tokenizer = load_tokenizer(target_name)
    target = load_model(target_name, device_map, target_dtype)
    draft = load_model(draft_name, device_map, draft_dtype)
    t_dev = next(target.parameters()).device
    d_dev = next(draft.parameters()).device
    print(f"  Devices: target={t_dev}, draft={d_dev}")

    decoder = LinearSpecDecoder(target_model=target, draft_model=draft, tokenizer=tokenizer,
                                gamma=gamma, temperature=temp,
                                target_device=t_dev, draft_device=d_dev)
    _, stats = decoder.generate_and_measure(prompt, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id, verbose=verbose)
    print(f"  accept_rate={stats['accept_rate']:.4f}  tokens={stats['total_generated_tokens']}  time_s={stats['time_seconds']:.2f}")
    return stats['accept_rate']

def main():
    args = parse_args()

    pairs = [
        ("TechxGenus/DeepSeek-V2-Lite-AWQ", "deepseek-ai/DeepSeek-V2-Lite"),
        ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "meta-llama/Llama-2-7b-chat-hf"),
    ]
    temps = [0.0, 0.6]

    results = []

    for draft_name, target_name in pairs:
        for temp in temps:
            per_seed_rates = []
            for i in range(args.n_seeds):
                seed = args.seed_start + i
                rate = run_one_pair(draft_name, target_name, args.prompt, args.gamma, temp,
                                    args.max_new_tokens, seed, args.device_map,
                                    resolve_dtype(args.draft_torch_dtype), resolve_dtype(args.target_torch_dtype),
                                    verbose=args.verbose)
                per_seed_rates.append(rate)
                # optionally delete models to free memory before next seed (but we reload in run_one_pair)
            mean = statistics.mean(per_seed_rates)
            stdev = statistics.stdev(per_seed_rates) if len(per_seed_rates) > 1 else 0.0
            results.append({
                "pair": f"{draft_name} -> {target_name}",
                "temp": temp,
                "rates": per_seed_rates,
                "mean": mean,
                "stdev": stdev,
            })
            print(f"\nSummary for {draft_name} -> {target_name} temp={temp}: mean={mean:.4f} stdev={stdev:.4f} seeds={args.n_seeds}")

    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    for r in results:
        print(f"{r['pair']:<65} temp={r['temp']:<4} mean={r['mean']:.4%} stdev={r['stdev']:.4%} rates={['{:.4f}'.format(x) for x in r['rates']]}")

if __name__ == "__main__":
    main()