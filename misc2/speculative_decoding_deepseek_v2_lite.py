#!/usr/bin/env python3
"""
Speculative Decoding for DeepSeek-V2-Lite (trust_remote_code=True 版本)

關鍵發現:
  deepseek-ai/DeepSeek-V2-Lite 使用 trust_remote_code=True，
  forward 的 signature 是舊版:
    forward(input_ids, attention_mask, position_ids, past_key_values,
            inputs_embeds, use_cache, output_attentions, 
            output_hidden_states, return_dict)
  
  沒有 cache_position！
  past_key_values 是 tuple of tuples: ((k, v), (k, v), ...)
  attention_mask 是 2D: (batch, seq_len) → 模型內部自行生成 4D causal mask
  position_ids 用來驅動 RoPE

KV Cache Rollback:
  reject 時截斷 past_key_values 每一層的 k, v tensor 的 seq 維度
  同時修正 position_ids 和 attention_mask
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Dict, List, Optional, Union
import time
import numpy as np


# ============ KV Cache 操作工具 ============

def truncate_kv_cache(past_key_values, max_len: int):
    """
    截斷 KV cache 到 max_len。
    
    DeepSeek-V2-Lite (trust_remote_code) 的 KV cache 格式:
      past_key_values 是一個 tuple，每個元素是一層的 (key, value)
      key shape: (batch, num_kv_heads, seq_len, head_dim)
      value shape: (batch, num_kv_heads, seq_len, head_dim)
    
    注意: DeepSeek-V2 的 MLA 讓 key 和 value 的 head_dim 可能不同！
    但 seq_len 維度始終在 dim=2。
    """
    if past_key_values is None:
        return None
    
    truncated = []
    for layer_kv in past_key_values:
        k, v = layer_kv[0], layer_kv[1]
        truncated.append((
            k[:, :, :max_len, :],
            v[:, :, :max_len, :],
        ))
    return tuple(truncated)


def get_kv_cache_len(past_key_values) -> int:
    """取得 KV cache 的序列長度。"""
    if past_key_values is None or len(past_key_values) == 0:
        return 0
    return past_key_values[0][0].shape[2]


class SpeculativeDecoderDeepSeek:
    """
    Speculative Decoding with KV Cache for DeepSeek-V2-Lite.
    
    適配 trust_remote_code=True 的舊版 API:
    - 使用 position_ids 驅動 RoPE
    - 使用 attention_mask (2D) 生成 causal mask
    - past_key_values 是 tuple of (key, value) tuples
    - Rollback = 截斷 KV tuple + forward 最後一個 token
    """
    
    def __init__(
        self,
        target_model: AutoModelForCausalLM,
        target_tokenizer: AutoTokenizer,
        draft_model: AutoModelForCausalLM = None,
        gamma: int = 5,
        temperature: float = 1.0,
        device: str = None
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        self.target_model = target_model.eval()
        self.target_tokenizer = target_tokenizer
        self.draft_model = (draft_model if draft_model is not None else target_model).eval()
        self.gamma = gamma
        self.temperature = temperature
        self.same_model = (self.draft_model is self.target_model)
    
    @torch.no_grad()
    def _sample_token(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Sample a token. Returns shape (1, 1)."""
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if logits.dim() == 3:
            logits = logits[:, -1, :]
        if temperature <= 1e-6:
            return torch.argmax(logits, dim=-1, keepdim=True)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    
    @torch.no_grad()
    def _get_distribution(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Get probability distribution. Returns shape (vocab_size,)."""
        if logits.dim() == 3:
            logits = logits[0, -1, :]
        elif logits.dim() == 2:
            logits = logits[0]
        if temperature <= 1e-6:
            dist = torch.zeros_like(logits)
            dist[torch.argmax(logits)] = 1.0
            return dist
        return F.softmax(logits / temperature, dim=-1)
    
    @torch.no_grad()
    def _model_forward(
        self,
        model: AutoModelForCausalLM,
        input_ids: torch.Tensor,
        past_key_values=None,
        position_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
    ):
        """
        對模型做 forward pass，適配 trust_remote_code 的舊版 API。
        
        Args:
            input_ids: (batch, seq_len) - 只有新的 tokens
            past_key_values: tuple of (key, value) per layer, or None
            position_ids: (batch, seq_len) - 新 tokens 的絕對位置
            attention_mask: (batch, total_len) - 1 表示 attend, 0 表示不 attend
                           total_len = past_len + new_len
        
        Returns:
            logits: (batch, seq_len, vocab_size)
            new_past_key_values: updated cache
        """
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        return outputs.logits, outputs.past_key_values
    
    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor):
        """
        Prefill: 對 prompt 做完整 forward pass，建立初始 KV cache。
        
        Returns:
            draft_past: draft model 的 KV cache
            target_past: target model 的 KV cache
            draft_last_logits: shape (1, 1, vocab)
            target_last_logits: shape (1, 1, vocab)
        """
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=self.device)
        
        # Draft model prefill
        draft_logits, draft_past = self._model_forward(
            self.draft_model, input_ids,
            past_key_values=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        draft_last_logits = draft_logits[:, -1:, :]  # (1, 1, vocab)
        
        # Target model prefill
        target_logits, target_past = self._model_forward(
            self.target_model, input_ids,
            past_key_values=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        target_last_logits = target_logits[:, -1:, :]  # (1, 1, vocab)
        
        return draft_past, target_past, draft_last_logits, target_last_logits
    
    @torch.no_grad()
    def _draft_generate(
        self,
        draft_past,
        first_token_logits: torch.Tensor,
        seq_offset: int,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], object]:
        """
        Draft 階段: 用 KV cache 增量生成 gamma 個 tokens。
        
        每次只 forward 1 個 token:
        - position_ids = [[current_pos]]
        - attention_mask = [[1, 1, ..., 1]] (長度 = past_len + 1)
        - input_ids = [[token]]
        
        Args:
            draft_past: draft model 的 KV cache
            first_token_logits: (1, 1, vocab) 上一輪末尾的 logits
            seq_offset: 下一個 token 的絕對位置
        
        Returns:
            draft_tokens: (1, gamma)
            draft_distributions: list of gamma distributions
            draft_past_after: 更新後的 KV cache
        """
        draft_tokens = []
        draft_distributions = []
        current_past = draft_past
        current_logits = first_token_logits
        current_pos = seq_offset
        
        for _ in range(self.gamma):
            # 記錄 distribution
            dist = self._get_distribution(current_logits, self.temperature)
            draft_distributions.append(dist)
            
            # Sample
            token = self._sample_token(current_logits, self.temperature)  # (1, 1)
            draft_tokens.append(token)
            
            # Forward 1 token
            past_len = get_kv_cache_len(current_past)
            attn_mask = torch.ones((1, past_len + 1), dtype=torch.long, device=self.device)
            pos_ids = torch.tensor([[current_pos]], device=self.device)
            
            current_logits, current_past = self._model_forward(
                self.draft_model, token,
                past_key_values=current_past,
                position_ids=pos_ids,
                attention_mask=attn_mask,
            )
            current_pos += 1
        
        draft_tokens_tensor = torch.cat(draft_tokens, dim=1)  # (1, gamma)
        return draft_tokens_tensor, draft_distributions, current_past
    
    @torch.no_grad()
    def _target_verify(
        self,
        target_past,
        draft_tokens: torch.Tensor,
        seq_offset: int,
    ):
        """
        Verify 階段: target model 一次 forward pass 驗證所有 draft tokens。
        
        一次 forward gamma 個 tokens:
        - position_ids = [[seq_offset, seq_offset+1, ..., seq_offset+gamma-1]]
        - attention_mask = [[1, 1, ..., 1]] (長度 = past_len + gamma)
        - input_ids = draft_tokens (1, gamma)
        
        Returns:
            target_logits: (1, gamma, vocab_size)
            target_past_after: 更新後的 KV cache
        """
        gamma = draft_tokens.shape[1]
        past_len = get_kv_cache_len(target_past)
        
        pos_ids = torch.arange(
            seq_offset, seq_offset + gamma, device=self.device
        ).unsqueeze(0)  # (1, gamma)
        
        attn_mask = torch.ones(
            (1, past_len + gamma), dtype=torch.long, device=self.device
        )
        
        target_logits, target_past_after = self._model_forward(
            self.target_model, draft_tokens,
            past_key_values=target_past,
            position_ids=pos_ids,
            attention_mask=attn_mask,
        )
        
        return target_logits, target_past_after
    
    @torch.no_grad()
    def _speculative_sampling_step(
        self,
        input_ids: torch.Tensor,
        draft_past,
        target_past,
        target_last_logits: torch.Tensor,
        draft_last_logits: torch.Tensor,
    ):
        """
        一個完整的 speculative sampling step。
        
        流程:
        1. Draft: 增量生成 gamma tokens（draft KV cache 增長 gamma）
        2. Verify: target 一次 forward 驗證（target KV cache 增長 gamma）
        3. Accept/Reject
        4. Rollback: 截斷 KV cache + forward 最後一個 token
        """
        prefix_len = input_ids.shape[1]
        
        # ========== 1. DRAFT ==========
        draft_tokens, draft_distributions, draft_past_after = self._draft_generate(
            draft_past, draft_last_logits, prefix_len
        )
        draft_count = draft_tokens.shape[1]
        
        # ========== 2. VERIFY ==========
        target_logits, target_past_after = self._target_verify(
            target_past, draft_tokens, prefix_len
        )
        
        # ========== 3. ACCEPT/REJECT ==========
        # target_logits[:, i, :] = P_target(·| prefix, d1...d_{i+1})
        #   → 用來驗證 d_{i+2} (for i=0..gamma-2)
        #   → target_logits[:, gamma-1, :] 是 bonus logits
        # target_last_logits = P_target(·| prefix) → 用來驗證 d1
        
        accepted_tokens = []
        accepted_draft_count = 0
        
        for i in range(draft_count):
            draft_token = draft_tokens[0, i].item()
            
            # Target distribution
            if i == 0:
                t_dist = self._get_distribution(target_last_logits, self.temperature)
            else:
                t_dist = self._get_distribution(
                    target_logits[:, i - 1, :], self.temperature
                )
            
            # Draft distribution
            d_dist = draft_distributions[i]
            
            p = t_dist[draft_token].item()
            q = d_dist[draft_token].item()
            
            if self.temperature <= 1e-6:
                accept = (draft_token == torch.argmax(t_dist).item())
            else:
                accept_prob = 1.0 if q < 1e-12 else min(1.0, p / (q + 1e-12))
                accept = (torch.rand(1, device=self.device).item() < accept_prob)
            
            if accept:
                accepted_tokens.append(draft_token)
                accepted_draft_count += 1
            else:
                if self.temperature <= 1e-6:
                    resampled = torch.argmax(t_dist).item()
                else:
                    accept_prob_val = min(1.0, p / (q + 1e-12)) if q > 1e-12 else 1.0
                    residual = torch.clamp(t_dist - d_dist * accept_prob_val, min=0)
                    if residual.sum() < 1e-12:
                        residual = t_dist
                    residual = residual / residual.sum()
                    resampled = torch.multinomial(residual, 1).item()
                accepted_tokens.append(resampled)
                break
        
        # ========== 4. BONUS TOKEN ==========
        all_accepted = (accepted_draft_count == draft_count)
        
        if all_accepted:
            bonus_logits = target_logits[:, -1:, :]
            bonus_token = self._sample_token(bonus_logits, self.temperature).item()
            accepted_tokens.append(bonus_token)
        
        n_new = len(accepted_tokens)
        
        # ========== 5. ROLLBACK KV CACHE ==========
        #
        # 截斷到 prefix_len + accepted_draft_count
        # 然後 forward 最後一個 token (resampled 或 bonus)
        #
        # 為什麼？
        # - draft_past_after 長度 = prefix_len + gamma
        #   但只有前 accepted_draft_count 個 draft tokens 是正確的
        # - target_past_after 長度 = prefix_len + gamma，同理
        # - 最後一個 token (resampled/bonus) 的 KV 還不在 cache 裡
        #   (如果是 resampled，cache 裡放的是被 reject 的 draft token)
        #   (如果是 bonus，cache 裡沒有這個 token 的 KV)
        #
        # 所以: 截斷到 prefix_len + accepted_draft_count
        #       再 forward 最後一個 token
        
        truncate_len = prefix_len + accepted_draft_count
        
        new_draft_past = truncate_kv_cache(draft_past_after, truncate_len)
        new_target_past = truncate_kv_cache(target_past_after, truncate_len)
        
        # Forward 最後一個 token
        last_token = torch.tensor([[accepted_tokens[-1]]], device=self.device)
        last_pos = torch.tensor([[truncate_len]], device=self.device)
        last_attn_mask = torch.ones(
            (1, truncate_len + 1), dtype=torch.long, device=self.device
        )
        
        new_draft_logits, new_draft_past = self._model_forward(
            self.draft_model, last_token,
            past_key_values=new_draft_past,
            position_ids=last_pos,
            attention_mask=last_attn_mask,
        )
        
        new_target_logits, new_target_past = self._model_forward(
            self.target_model, last_token,
            past_key_values=new_target_past,
            position_ids=last_pos,
            attention_mask=last_attn_mask,
        )
        
        # 構建新序列
        new_token_ids = torch.tensor([accepted_tokens], device=self.device)
        new_input_ids = torch.cat([input_ids, new_token_ids], dim=1)
        
        return (
            new_input_ids,
            accepted_draft_count,
            draft_count,
            new_draft_past,
            new_target_past,
            new_target_logits,
            new_draft_logits,
        )
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        eos_token_id: int = None,
        verbose: bool = False
    ) -> Tuple[str, Dict]:
        inputs = self.target_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True
        ).to(self.device)
        input_ids = inputs["input_ids"]
        prompt_len = input_ids.shape[1]
        
        # Prefill
        draft_past, target_past, draft_last_logits, target_last_logits = \
            self._prefill(input_ids)
        
        total_accepted = 0
        total_proposed = 0
        total_generated = 0
        steps = 0
        start_time = time.time()
        
        while total_generated < max_new_tokens:
            prev_len = input_ids.shape[1]
            
            (
                input_ids,
                accepted,
                proposed,
                draft_past,
                target_past,
                target_last_logits,
                draft_last_logits,
            ) = self._speculative_sampling_step(
                input_ids,
                draft_past,
                target_past,
                target_last_logits,
                draft_last_logits,
            )
            
            total_accepted += accepted
            total_proposed += proposed
            total_generated += (input_ids.shape[1] - prev_len)
            steps += 1
            
            if eos_token_id is not None:
                new_tokens = input_ids[0, prev_len:]
                eos_pos = (new_tokens == eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    eos_idx = eos_pos[0].item()
                    input_ids = input_ids[:, :prev_len + eos_idx + 1]
                    total_generated = input_ids.shape[1] - prompt_len
                    cache_len = prev_len + eos_idx + 1
                    draft_past = truncate_kv_cache(draft_past, cache_len)
                    target_past = truncate_kv_cache(target_past, cache_len)
                    break
            
            if verbose and steps % 3 == 0:
                accept_rate = total_accepted / max(total_proposed, 1)
                speed = total_generated / (time.time() - start_time + 1e-6)
                cache_len = get_kv_cache_len(draft_past)
                print(f"Step {steps}: accepted={accepted}/{proposed}, "
                      f"accept_rate={accept_rate:.1%}, speed={speed:.1f} tok/s, "
                      f"cache_len={cache_len}")
        
        actual_gen = input_ids.shape[1] - prompt_len
        if actual_gen > max_new_tokens:
            extra = actual_gen - max_new_tokens
            input_ids = input_ids[:, :-extra]
            total_generated = max_new_tokens
        
        generated_ids = input_ids[0, prompt_len:prompt_len + total_generated]
        output_text = self.target_tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        total_time = time.time() - start_time
        accept_rate = total_accepted / max(total_proposed, 1)
        stats = {
            "accept_rate": accept_rate,
            "total_generated_tokens": total_generated,
            "steps": steps,
            "time_seconds": total_time,
            "tokens_per_second": total_generated / max(total_time, 1e-6),
            "token_ids": generated_ids.cpu(),
            "device": str(self.device),
            "gamma": self.gamma,
            "temperature": self.temperature
        }
        
        return output_text, stats


# ============ Standard Decoding Benchmark ============
def benchmark_standard_decoding(model, tokenizer, prompt, max_new_tokens=100,
                                 temperature=1.0, device="cuda"):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    
    start_time = time.time()
    if temperature <= 1e-6:
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id)
    else:
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature,
            pad_token_id=tokenizer.eos_token_id)
    total_time = time.time() - start_time
    
    gen_len = min(max_new_tokens, output.shape[1] - prompt_len)
    generated_ids = output[0, prompt_len:prompt_len + gen_len]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    stats = {
        "time_seconds": total_time,
        "tokens_per_second": gen_len / total_time,
        "total_tokens": gen_len,
        "device": device
    }
    return output_text, stats


# ============ Main ============
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.empty_cache()
    
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model: {model_name}")
    print(f"Device: {device}")
    print(f"⚠️  DeepSeek-V2-Lite: 16B total params (2.4B activated per token)")
    print(f"   BF16 ≈ 32GB GPU memory\n")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    
    first_param_device = next(model.parameters()).device
    print(f"Model loaded. First param device: {first_param_device}")
    
    prompt = "The future of artificial intelligence is"
    
    # ======================================================================
    # TEST 1: Correctness — temperature=0, draft=target
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 1: Correctness (draft=target, temperature=0)")
    print("         Speculative decoding must match greedy decoding exactly")
    print("="*70)
    
    # 1a. Standard greedy
    torch.manual_seed(42)
    std_output = model.generate(
        **tokenizer(prompt, return_tensors="pt").to(first_param_device),
        max_new_tokens=30,
        do_sample=False,
        eos_token_id=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_len = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
    std_ids = std_output[0, prompt_len:prompt_len + 30].cpu()
    print(f"Standard greedy IDs (first 15): {std_ids[:15].tolist()}")
    print(f"Standard greedy text: {tokenizer.decode(std_ids, skip_special_tokens=True)}")
    
    # 1b. Speculative with KV Cache
    torch.manual_seed(42)
    decoder_kv = SpeculativeDecoderDeepSeek(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.0,
        device=first_param_device
    )
    
    _, spec_stats = decoder_kv.generate(
        prompt, max_new_tokens=30, eos_token_id=None, verbose=True
    )
    spec_ids = spec_stats["token_ids"]
    
    print(f"\nSpeculative KV IDs  (first 15): {spec_ids[:15].tolist()}")
    print(f"Standard greedy IDs (first 15): {std_ids[:15].tolist()}")
    
    if torch.equal(spec_ids, std_ids):
        print("\n✅✅✅ TEST 1 PASSED: TOKEN IDS MATCH EXACTLY ✅✅✅")
    else:
        print("\n❌ TEST 1 FAILED: Outputs differ!")
        for i in range(min(len(spec_ids), len(std_ids))):
            if spec_ids[i] != std_ids[i]:
                print(f"  First mismatch at position {i}: "
                      f"spec={spec_ids[i].item()}, std={std_ids[i].item()}")
                break
    
    print(f"\nAccept rate: {spec_stats['accept_rate']:.1%} (should be 100% when draft=target)")
    assert spec_stats['accept_rate'] > 0.95, \
        f"Accept rate {spec_stats['accept_rate']:.1%} too low for same model!"
    
    # ======================================================================
    # TEST 2: Stochastic Sampling (draft = target, temperature=0.7)
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 2: Stochastic Sampling (draft=target, temperature=0.7)")
    print("         Accept rate should be ~100%")
    print("="*70)
    
    torch.manual_seed(42)
    decoder_stoch = SpeculativeDecoderDeepSeek(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.7,
        device=first_param_device
    )
    
    output_stoch, stats_stoch = decoder_stoch.generate(
        prompt, max_new_tokens=50, eos_token_id=tokenizer.eos_token_id, verbose=True
    )
    
    print(f"\nGenerated: {output_stoch[:150]}...")
    print(f"Accept rate: {stats_stoch['accept_rate']:.1%}")
    print(f"Speed: {stats_stoch['tokens_per_second']:.1f} tok/s")
    print(f"Steps: {stats_stoch['steps']}")
    
    assert stats_stoch['accept_rate'] > 0.95, \
        f"Accept rate {stats_stoch['accept_rate']:.1%} too low!"
    print("\n✅✅✅ TEST 2 PASSED ✅✅✅")
    
    # ======================================================================
    # TEST 3: Speed Comparison
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 3: Speed Comparison — KV Cache Speculative vs Standard")
    print("="*70)
    
    max_tokens = 100
    
    print(f"\n[1] Standard decoding ({max_tokens} tokens)...")
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    std_text, std_stats = benchmark_standard_decoding(
        model, tokenizer, prompt, max_new_tokens=max_tokens,
        temperature=0.7, device=first_param_device
    )
    
    print(f"[2] Speculative KV Cache (draft=target, gamma=5)...")
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    spec_kv = SpeculativeDecoderDeepSeek(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.7,
        device=first_param_device
    )
    spec_kv_text, spec_kv_stats = spec_kv.generate(
        prompt, max_new_tokens=max_tokens, eos_token_id=None, verbose=False
    )
    
    print("\n" + "-"*70)
    print(f"{'Method':<45} {'Time':>8} {'Tok/s':>10} {'Accept':>8} {'Steps':>6}")
    print("-"*70)
    
    print(f"{'Standard autoregressive':<45} "
          f"{std_stats['time_seconds']:>7.3f}s "
          f"{std_stats['tokens_per_second']:>9.1f} "
          f"{'—':>8} {'—':>6}")
    
    print(f"{'Speculative KV Cache (draft=target)':<45} "
          f"{spec_kv_stats['time_seconds']:>7.3f}s "
          f"{spec_kv_stats['tokens_per_second']:>9.1f} "
          f"{spec_kv_stats['accept_rate']:>7.1%} "
          f"{spec_kv_stats['steps']:>6}")
    
    speedup = std_stats['time_seconds'] / spec_kv_stats['time_seconds']
    print(f"\n  → {'✅ Speedup' if speedup > 1 else '⚠️  Slowdown'}: {speedup:.2f}x")
    
    print("""
💡 NOTE: draft=target 時 accept rate 是 100%，但不一定更快，因為:
   - 每步需要 2 次 forward (draft + verify) 而不是 1 次
   - 當 draft ≠ target 且 draft << target 時，才能真正加速
   - 例如: target=DeepSeek-V2-236B, draft=DeepSeek-V2-Lite → 顯著加速
""")
    
    # ======================================================================
    # Summary
    # ======================================================================
    print("="*70)
    print("KV CACHE ROLLBACK 核心流程")
    print("="*70)
    print("""
  prefix: [A B C D E]     KV cache len = 5

  Draft (逐 token, 利用 KV cache):
    forward(d1, pos=[5], attn_mask=[1]*6,  past=cache_5)  → cache_6
    forward(d2, pos=[6], attn_mask=[1]*7,  past=cache_6)  → cache_7
    forward(d3, pos=[7], attn_mask=[1]*8,  past=cache_7)  → cache_8
    forward(d4, pos=[8], attn_mask=[1]*9,  past=cache_8)  → cache_9
    forward(d5, pos=[9], attn_mask=[1]*10, past=cache_9)  → cache_10

  Verify (一次 forward, gamma 個 tokens):
    forward([d1,d2,d3,d4,d5], pos=[5,6,7,8,9],
            attn_mask=[1]*10, past=target_cache_5) → target_cache_10

  Accept/Reject:
    d1 ✅, d2 ✅, d3 ❌ → resample d3'

  ROLLBACK:
    truncate_kv_cache(draft_cache_10, 7)   → draft_cache_7
    truncate_kv_cache(target_cache_10, 7)  → target_cache_7
    
    forward(d3', pos=[7], attn_mask=[1]*8, past=cache_7)
      → draft_cache_8, target_cache_8
      → new_draft_logits, new_target_logits (下一輪用)

  新 prefix: [A B C D E d1 d2 d3']  KV cache len = 8 ✅
""")
    
    print("="*70)
    print("ALL TESTS COMPLETED")
    print("="*70)