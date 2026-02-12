#!/usr/bin/env python3
"""
Speculative Decoding: DeepSeek-V2-Lite (target) + DeepSeek-V2-Lite-AWQ (draft)

4D mask convention for trust_remote_code DeepSeek-V2:
  1.0 = attend, 0.0 = masked (boolean-style)
  Model internally inverts and fills with -inf.
  
CRITICAL: mask dtype must match model's compute dtype!
  - AWQ (float16) → mask dtype = float16
  - BF16 target → mask dtype = bfloat16
  Otherwise masked_fill overflows.
"""
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Dict, List
import numpy as np


# ============ 4D Boolean Mask Builders ============
# Convention: 1.0 = attend, 0.0 = masked

def build_prefill_mask(seq_len, device, dtype):
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)

def build_decode_mask(kv_len, device, dtype):
    return torch.ones(1, 1, 1, kv_len, dtype=dtype, device=device)

def build_verify_mask(q_len, kv_len, past_len, device, dtype):
    row = torch.arange(q_len, device=device).view(-1, 1)
    col = torch.arange(kv_len, device=device).view(1, -1)
    valid = col <= (past_len + row)
    mask = torch.where(valid,
                       torch.tensor(1.0, dtype=dtype, device=device),
                       torch.tensor(0.0, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


# ============ KV Cache Utilities ============

def clone_kv(pkv):
    if pkv is None:
        return None
    return tuple(tuple(t.clone() for t in layer) for layer in pkv)

def kv_seq_len(pkv):
    if pkv is None or len(pkv) == 0:
        return 0
    return pkv[0][0].shape[2]


def get_model_dtype(model):
    """Get the compute dtype of the model (from first parameter)."""
    return next(model.parameters()).dtype


# ============ Speculative Decoder ============

class SpeculativeDecoderDeepSeek:
    
    def __init__(self, target_model, draft_model, tokenizer,
                 gamma=5, temperature=1.0,
                 target_device=None, draft_device=None):
        self.target = target_model.eval()
        self.draft = draft_model.eval()
        self.tok = tokenizer
        self.gamma = gamma
        self.temp = temperature
        self.t_dev = target_device or next(target_model.parameters()).device
        self.d_dev = draft_device or next(draft_model.parameters()).device
        # Each model may have a different dtype!
        self.t_dtype = get_model_dtype(target_model)
        self.d_dtype = get_model_dtype(draft_model)
    
    # ---------- sampling ----------
    
    def _dist(self, logits):
        if logits.dim() == 3:
            logits = logits[0, -1]
        elif logits.dim() == 2:
            logits = logits[0]
        if self.temp <= 1e-6:
            d = torch.zeros_like(logits)
            d[logits.argmax()] = 1.0
            return d
        return F.softmax(logits / self.temp, dim=-1)
    
    def _sample(self, dist):
        if self.temp <= 1e-6:
            return dist.argmax().item()
        return torch.multinomial(dist, 1).item()
    
    # ---------- model forward ----------
    
    @torch.no_grad()
    def _prefill(self, model, input_ids, device, dtype):
        """Prefill with 4D lower-triangular causal mask."""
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
        """Single-token decode with all-ones mask."""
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
    def _verify_batch(self, model, tokens, past, start_pos, device, dtype):
        """Multi-token verify with causal boolean mask."""
        gamma = tokens.shape[1]
        pk = kv_seq_len(past)
        mask = build_verify_mask(gamma, pk + gamma, pk, device, dtype)
        pid = torch.arange(start_pos, start_pos + gamma, device=device).unsqueeze(0)
        out = model(
            input_ids=tokens.to(device),
            attention_mask=mask,
            position_ids=pid,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        return out.logits
    
    @torch.no_grad()
    def _rebuild(self, model, saved_past, tokens_list, start_pos, device, dtype):
        """Re-forward accepted tokens from snapshot to rebuild cache."""
        n = len(tokens_list)
        inp = torch.tensor([tokens_list], device=device)
        pk = kv_seq_len(saved_past)
        
        if n == 1:
            mask = build_decode_mask(pk + 1, device, dtype)
            pid = torch.tensor([[start_pos]], device=device)
        else:
            mask = build_verify_mask(n, pk + n, pk, device, dtype)
            pid = torch.arange(start_pos, start_pos + n, device=device).unsqueeze(0)
        
        out = model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pid,
            past_key_values=saved_past,
            use_cache=True,
            return_dict=True,
        )
        return out.logits, out.past_key_values
    
    # ---------- speculative step ----------
    
    @torch.no_grad()
    def _step(self, d_past, t_past, d_last_logits, t_last_logits, pos):
        
        # ===== 1. DRAFT =====
        draft_tokens = []
        draft_dists = []
        cur_past = d_past
        cur_logits = d_last_logits
        
        for i in range(self.gamma):
            dist = self._dist(cur_logits)
            tok = self._sample(dist)
            draft_tokens.append(tok)
            draft_dists.append(dist)
            
            cur_logits, cur_past = self._decode_one(
                self.draft, tok, cur_past, pos + i, self.d_dev, self.d_dtype)
        
        # ===== 2. SNAPSHOT =====
        snap_d = clone_kv(d_past)
        snap_t = clone_kv(t_past)
        
        # ===== 3. VERIFY =====
        dtok = torch.tensor([draft_tokens], device=self.t_dev)
        v_logits = self._verify_batch(
            self.target, dtok, t_past, pos, self.t_dev, self.t_dtype)
        
        # ===== 4. ACCEPT/REJECT =====
        accepted = []
        n_accept = 0
        
        for i in range(self.gamma):
            d_tok = draft_tokens[i]
            
            if i == 0:
                t_d = self._dist(t_last_logits)
            else:
                t_d = self._dist(v_logits[:, i-1:i, :])
            
            d_d = draft_dists[i].to(self.t_dev)
            
            p = t_d[d_tok].item()
            q = d_d[d_tok].item()
            
            if self.temp <= 1e-6:
                ok = (d_tok == t_d.argmax().item())
            else:
                ap = 1.0 if q < 1e-12 else min(1.0, p / (q + 1e-12))
                ok = (torch.rand(1).item() < ap)
            
            if ok:
                accepted.append(d_tok)
                n_accept += 1
            else:
                if self.temp <= 1e-6:
                    accepted.append(t_d.argmax().item())
                else:
                    ap_v = min(1.0, p / (q + 1e-12)) if q > 1e-12 else 1.0
                    res = torch.clamp(t_d - d_d * ap_v, min=0)
                    if res.sum() < 1e-12:
                        res = t_d
                    res = res / res.sum()
                    accepted.append(torch.multinomial(res, 1).item())
                break
        
        # ===== 5. BONUS =====
        if n_accept == self.gamma:
            bonus_d = self._dist(v_logits[:, -1:, :])
            accepted.append(self._sample(bonus_d))
        
        # ===== 6. REBUILD =====
        new_d_logits, new_d_past = self._rebuild(
            self.draft, snap_d, accepted, pos, self.d_dev, self.d_dtype)
        new_t_logits, new_t_past = self._rebuild(
            self.target, snap_t, accepted, pos, self.t_dev, self.t_dtype)
        
        return (
            accepted, n_accept, self.gamma,
            new_d_past, new_t_past,
            new_d_logits[:, -1:, :],
            new_t_logits[:, -1:, :],
        )
    
    # ---------- generate ----------
    
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=50, eos_token_id=None,
                 verbose=False):
        inp = self.tok(prompt, return_tensors="pt")
        input_ids = inp["input_ids"]
        plen = input_ids.shape[1]
        
        d_logits, d_past = self._prefill(
            self.draft, input_ids, self.d_dev, self.d_dtype)
        t_logits, t_past = self._prefill(
            self.target, input_ids, self.t_dev, self.t_dtype)
        
        d_ll = d_logits[:, -1:, :]
        t_ll = t_logits[:, -1:, :]
        
        tokens = input_ids[0].tolist()
        tot_acc = tot_prop = tot_gen = steps = 0
        t0 = time.time()
        
        while tot_gen < max_new_tokens:
            pos = plen + tot_gen
            
            acc, na, np_, d_past, t_past, d_ll, t_ll = \
                self._step(d_past, t_past, d_ll, t_ll, pos)
            
            tot_acc += na
            tot_prop += np_
            
            eos_found = False
            for j, tk in enumerate(acc):
                if eos_token_id and tk == eos_token_id:
                    acc = acc[:j+1]
                    eos_found = True
                    break
            
            tokens.extend(acc)
            tot_gen += len(acc)
            steps += 1
            
            if verbose and steps % 3 == 0:
                r = tot_acc / max(tot_prop, 1)
                s = tot_gen / (time.time() - t0 + 1e-6)
                print(f"Step {steps}: accepted={na}/{np_}, "
                      f"rate={r:.1%}, speed={s:.1f} tok/s, "
                      f"cache={kv_seq_len(d_past)}")
            
            if eos_found:
                break
        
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
            "gamma": self.gamma,
            "temperature": self.temp,
        }


# ============ Main ============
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
    # TEST 0: Mask consistency checks
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 0: Mask consistency (prefill vs incremental, seq vs batch)")
    print("="*70)
    
    inp_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(d_dev)
    
    # Full prefill
    mask_full = build_prefill_mask(plen, d_dev, d_dtype)
    pos_full = torch.arange(plen, device=d_dev).unsqueeze(0)
    with torch.no_grad():
        full_out = draft_model(
            input_ids=inp_ids, attention_mask=mask_full,
            position_ids=pos_full, use_cache=True, return_dict=True)
    full_logits = full_out.logits
    full_cache = full_out.past_key_values
    
    # Prefill (plen-1) + decode 1
    mask_part = build_prefill_mask(plen - 1, d_dev, d_dtype)
    pos_part = torch.arange(plen - 1, device=d_dev).unsqueeze(0)
    with torch.no_grad():
        part_out = draft_model(
            input_ids=inp_ids[:, :-1], attention_mask=mask_part,
            position_ids=pos_part, use_cache=True, return_dict=True)
    part_cache = part_out.past_key_values
    
    pk = kv_seq_len(part_cache)
    mask_dec = build_decode_mask(pk + 1, d_dev, d_dtype)
    pid = torch.tensor([[plen - 1]], device=d_dev)
    with torch.no_grad():
        dec_out = draft_model(
            input_ids=inp_ids[:, -1:], attention_mask=mask_dec,
            position_ids=pid, past_key_values=part_cache,
            use_cache=True, return_dict=True)
    
    fl = full_logits[0, -1].float()
    il = dec_out.logits[0, -1].float()
    diff = (fl - il).abs().max().item()
    top5_f = fl.topk(5).indices.tolist()
    top5_i = il.topk(5).indices.tolist()
    print(f"Prefill vs incr: diff={diff:.4f}, top5 match={top5_f == top5_i} {'✅' if top5_f == top5_i else '❌'}")
    
    # Sequential vs batch verify
    seq_cache = clone_kv(full_cache)
    seq_logits = []
    next_t = fl.argmax().item()
    for i in range(3):
        lo, seq_cache = SpeculativeDecoderDeepSeek._decode_one(
            None, draft_model, next_t, seq_cache,
            kv_seq_len(seq_cache), d_dev, d_dtype)
        seq_logits.append(lo[0, -1].float())
        next_t = lo[0, -1].argmax().item()
    
    tok0 = fl.argmax().item()
    tok1 = seq_logits[0].argmax().item()
    tok2 = seq_logits[1].argmax().item()
    batch_inp = torch.tensor([[tok0, tok1, tok2]], device=d_dev)
    b_cache = clone_kv(full_cache)
    pk = kv_seq_len(b_cache)
    b_mask = build_verify_mask(3, pk + 3, pk, d_dev, d_dtype)
    b_pid = torch.arange(pk, pk + 3, device=d_dev).unsqueeze(0)
    with torch.no_grad():
        b_out = draft_model(
            input_ids=batch_inp, attention_mask=b_mask,
            position_ids=b_pid, past_key_values=b_cache,
            use_cache=True, return_dict=True)
    
    all_match = True
    for i in range(3):
        sl = seq_logits[i]
        bl = b_out.logits[0, i].float()
        d = (sl - bl).abs().max().item()
        match = sl.argmax().item() == bl.argmax().item()
        if not match: all_match = False
        print(f"  Verify pos {i}: diff={d:.4f} {'✅' if match else '❌'}")
    
    # Also verify target model mask works
    print("\nTarget model (bfloat16) mask check:")
    t_inp = inp_ids.to(t_dev)
    t_mask = build_prefill_mask(plen, t_dev, t_dtype)
    t_pos = torch.arange(plen, device=t_dev).unsqueeze(0)
    with torch.no_grad():
        t_out = target_model(
            input_ids=t_inp, attention_mask=t_mask,
            position_ids=t_pos, use_cache=True, return_dict=True)
    t_logits_check = t_out.logits[0, -1].float()
    has_nan = torch.isnan(t_logits_check).any().item()
    top5_t = t_logits_check.topk(5).indices.tolist()
    print(f"  nan={has_nan}, top5={top5_t} {'✅ no nan' if not has_nan else '❌ NaN!'}")
    
    if not has_nan and all_match:
        print("\n✅ All consistency checks passed!")
    
    # ======================================================================
    # TEST 1: Self-speculative (AWQ, temp=0)
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 1: Self-speculative (draft=target=AWQ, temp=0)")
    print("="*70)
    
    torch.manual_seed(42)
    with torch.no_grad():
        gen = inp_ids.clone()
        m_pf = build_prefill_mask(plen, d_dev, d_dtype)
        p_pf = torch.arange(plen, device=d_dev).unsqueeze(0)
        o = draft_model(input_ids=gen, attention_mask=m_pf,
                       position_ids=p_pf, use_cache=True, return_dict=True)
        cache_g = o.past_key_values
        logits_g = o.logits[:, -1, :]
        
        for step in range(30):
            nt = logits_g.argmax(dim=-1, keepdim=True)
            gen = torch.cat([gen, nt], dim=1)
            pk = kv_seq_len(cache_g)
            m = build_decode_mask(pk + 1, d_dev, d_dtype)
            p = torch.tensor([[pk]], device=d_dev)
            o = draft_model(input_ids=nt, attention_mask=m,
                           position_ids=p, past_key_values=cache_g,
                           use_cache=True, return_dict=True)
            cache_g = o.past_key_values
            logits_g = o.logits[:, -1, :]
    
    std_ids = gen[0, plen:plen+30].cpu()
    print(f"Manual greedy (first 10): {std_ids[:10].tolist()}")
    print(f"Text: {tokenizer.decode(std_ids, skip_special_tokens=True)}")
    
    torch.manual_seed(42)
    self_spec = SpeculativeDecoderDeepSeek(
        target_model=draft_model, draft_model=draft_model,
        tokenizer=tokenizer, gamma=5, temperature=0.0,
        target_device=d_dev, draft_device=d_dev,
    )
    output_self, stats_self = self_spec.generate(
        prompt, max_new_tokens=30, eos_token_id=None, verbose=True)
    spec_ids = stats_self["token_ids"][:30]
    
    print(f"\nSpec IDs (first 10): {spec_ids[:10].tolist()}")
    print(f"Std  IDs (first 10): {std_ids[:10].tolist()}")
    print(f"Accept rate: {stats_self['accept_rate']:.1%}")
    
    if torch.equal(spec_ids, std_ids):
        print("\n✅✅✅ TEST 1 PASSED ✅✅✅")
    else:
        print("\n❌ TEST 1: Mismatch")
        for i in range(min(len(spec_ids), len(std_ids))):
            if spec_ids[i] != std_ids[i]:
                print(f"  First diff at pos {i}: "
                      f"spec={spec_ids[i].item()}, std={std_ids[i].item()}")
                break
    
    assert stats_self['accept_rate'] > 0.95, \
        f"Accept rate too low: {stats_self['accept_rate']:.1%}"
    
    # ======================================================================
    # TEST 2: AWQ draft + BF16 target
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 2: AWQ draft + BF16 target (realistic)")
    print("="*70)
    
    torch.manual_seed(42)
    spec = SpeculativeDecoderDeepSeek(
        target_model=target_model, draft_model=draft_model,
        tokenizer=tokenizer, gamma=5, temperature=0.0,
        target_device=t_dev, draft_device=d_dev,
    )
    output_spec, stats_spec = spec.generate(
        prompt, max_new_tokens=100,
        eos_token_id=tokenizer.eos_token_id, verbose=True)
    
    print(f"\nGenerated: {output_spec[:200]}...")
    print(f"Accept rate: {stats_spec['accept_rate']:.1%}")
    print(f"Speed: {stats_spec['tokens_per_second']:.1f} tok/s")
    print(f"Steps: {stats_spec['steps']}")
    print("\n✅✅✅ TEST 2 COMPLETED ✅✅✅")
    
    # ======================================================================
    # TEST 3: Speed comparison
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 3: Speed Comparison")
    print("="*70)
    
    max_tok = 100
    
    print(f"\n[1] Standard target ({max_tok} tokens)...")
    torch.manual_seed(123)
    torch.cuda.synchronize()
    t0 = time.time()
    std_out = target_model.generate(
        **tokenizer(prompt, return_tensors="pt").to(t_dev),
        max_new_tokens=max_tok, do_sample=False, temperature=0.0,
        pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    std_time = time.time() - t0
    std_gen = std_out.shape[1] - plen
    
    print(f"[2] Speculative AWQ+BF16 ({max_tok} tokens)...")
    torch.manual_seed(123)
    spec2 = SpeculativeDecoderDeepSeek(
        target_model=target_model, draft_model=draft_model,
        tokenizer=tokenizer, gamma=5, temperature=0.0,
        target_device=t_dev, draft_device=d_dev)
    _, st2 = spec2.generate(prompt, max_new_tokens=max_tok,
                            eos_token_id=None, verbose=False)
    
    print(f"\n{'Method':<50} {'Time':>7} {'Tok/s':>7} {'Accept':>7} {'Steps':>6}")
    print("-"*80)
    print(f"{'Standard (BF16 target)':<50} "
          f"{std_time:>6.2f}s {std_gen/std_time:>6.1f} {'—':>7} {'—':>6}")
    print(f"{'Speculative (AWQ draft + BF16 target)':<50} "
          f"{st2['time_seconds']:>6.2f}s "
          f"{st2['tokens_per_second']:>6.1f} "
          f"{st2['accept_rate']:>6.1%} "
          f"{st2['steps']:>6}")
    
    sp = std_time / st2['time_seconds']
    print(f"\n  → {'✅ Speedup' if sp > 1 else '⚠️  Slowdown'}: {sp:.2f}x")
    
    print("\n" + "="*70)
    print("ALL TESTS COMPLETED")
    print("="*70)