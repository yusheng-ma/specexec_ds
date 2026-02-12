#!/usr/bin/env python3
"""
Speculative Decoding 實作 - 完整修正版 (修復維度錯誤)
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
from typing import Tuple, Optional
import time
import numpy as np

class SpeculativeDecoder:
    """手刻 Speculative Decoding (Leviathan et al. 2023)"""
    
    def __init__(
        self,
        target_model: AutoModelForCausalLM,
        target_tokenizer: AutoTokenizer,
        draft_model: Optional[AutoModelForCausalLM] = None,
        draft_tokenizer: Optional[AutoTokenizer] = None,
        gamma: int = 3,
        temperature: float = 1.0,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.target_model = target_model.to(device).eval()
        self.target_tokenizer = target_tokenizer
        self.draft_model = (draft_model if draft_model is not None else target_model).to(device).eval()
        self.draft_tokenizer = draft_tokenizer if draft_tokenizer is not None else target_tokenizer
        self.gamma = gamma
        self.temperature = temperature
        self.device = device
        
        assert self.target_tokenizer.vocab_size == self.draft_tokenizer.vocab_size, \
            f"Vocab size mismatch: target={self.target_tokenizer.vocab_size}, draft={self.draft_tokenizer.vocab_size}"
    
    @torch.no_grad()
    def _sample_token(self, logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        從 logits 採樣 token (安全處理維度)
        logits: [batch, vocab_size] -> returns [batch, 1]
        """
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)  # [vocab] -> [1, vocab]
        
        if temperature <= 1e-6:  # greedy
            return torch.argmax(logits, dim=-1, keepdim=True)  # [batch, 1]
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            return torch.multinomial(probs, num_samples=1)  # [batch, 1]
    
    @torch.no_grad()
    def _get_distribution(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """
        獲取概率分布 (安全處理維度)
        logits: [batch, vocab_size] 或 [vocab_size] -> returns [vocab_size] (1D)
        """
        # 處理可能的 1D 輸入 (如 target_logits[0, i])
        if logits.dim() == 1:
            logits_1d = logits
        else:  # logits.dim() == 2
            logits_1d = logits[0]  # 取第一個 batch (我們總是 batch_size=1)
        
        if temperature <= 1e-6:
            # 創建 one-hot 分布 (避免除零)
            dist = torch.zeros_like(logits_1d)
            max_idx = torch.argmax(logits_1d)
            dist[max_idx] = 1.0
            return dist  # [vocab_size]
        else:
            return F.softmax(logits_1d / temperature, dim=-1)  # [vocab_size]
    
    @torch.no_grad()
    def _speculative_sampling_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, int, int]:
        """
        執行一次 speculative decoding 步驟
        Returns:
            new_input_ids: 更新後的 input_ids
            accepted_draft_count: 本次接受的 draft tokens 數量
            draft_count: 本次 draft 模型生成的 token 數量
        """
        # 1. 使用 draft model 生成 gamma 個候選 tokens
        draft_input = input_ids.clone()
        draft_attention = attention_mask.clone()
        draft_tokens = []
        
        for _ in range(self.gamma):
            outputs = self.draft_model(
                input_ids=draft_input,
                attention_mask=draft_attention,
                use_cache=True
            )
            next_token = self._sample_token(outputs.logits[:, -1, :], self.temperature)
            draft_tokens.append(next_token)
            draft_input = torch.cat([draft_input, next_token], dim=1)
            draft_attention = torch.cat([draft_attention, torch.ones_like(next_token)], dim=1)
        
        draft_sequence = torch.cat(draft_tokens, dim=1)  # [1, gamma]
        draft_count = draft_sequence.size(1)
        
        # 2. 使用 target model 驗證所有候選 tokens + 1 個額外 token
        verify_input = torch.cat([input_ids, draft_sequence], dim=1)
        verify_attention = torch.cat([attention_mask, torch.ones_like(draft_sequence)], dim=1)
        
        target_outputs = self.target_model(
            input_ids=verify_input,
            attention_mask=verify_attention,
            use_cache=True
        )
        # logits 形狀: [1, total_seq_len, vocab_size]
        # 取對應 draft tokens 的 logits: 最後 draft_count+1 個位置中的前 draft_count 個
        target_logits = target_outputs.logits[:, -draft_count-1:-1, :]  # [1, draft_count, vocab]
        target_next_logits = target_outputs.logits[:, -1, :]  # [1, vocab]
        
        # 3. 驗證每個 draft token
        accepted_tokens = []
        accepted_draft_count = 0
        
        for i in range(draft_count):
            draft_token = draft_sequence[0, i].item()
            
            # 獲取 target 分布 (1D: [vocab_size])
            target_dist = self._get_distribution(target_logits[:, i, :], self.temperature)
            
            # 獲取 draft 分布 (1D: [vocab_size])
            if i == 0:
                draft_input_i = input_ids
                draft_attention_i = attention_mask
            else:
                draft_input_i = torch.cat([input_ids, draft_sequence[:, :i]], dim=1)
                draft_attention_i = torch.cat([
                    attention_mask,
                    torch.ones((1, i), device=self.device)
                ], dim=1)
            
            draft_outputs_i = self.draft_model(
                input_ids=draft_input_i,
                attention_mask=draft_attention_i,
                use_cache=True
            )
            # draft_outputs_i.logits[:, -1, :] 形狀: [1, vocab]
            draft_dist = self._get_distribution(draft_outputs_i.logits[:, -1, :], self.temperature)
            
            # 安全獲取概率 (處理邊界情況)
            p = target_dist[draft_token].item() if draft_token < len(target_dist) else 0.0
            q = draft_dist[draft_token].item() if draft_token < len(draft_dist) else 0.0
            
            # 計算接受概率 (安全處理除零)
            if q < 1e-12:
                accept_prob = 1.0 if p > 0 else 0.0
            else:
                accept_prob = min(1.0, p / (q + 1e-12))
            
            # 決定是否接受
            if self.temperature <= 1e-6:
                # greedy 模式：直接比較 token
                target_token = torch.argmax(target_logits[:, i, :]).item()
                accept = (draft_token == target_token)
            else:
                accept = (torch.rand(1).item() < accept_prob)
            
            if accept:
                accepted_tokens.append(draft_token)
                accepted_draft_count += 1
            else:
                # rejection: 從修正分布重新採樣
                if self.temperature <= 1e-6:
                    # greedy rejection: 直接使用 target greedy token
                    resampled_token = torch.argmax(target_logits[:, i, :]).item()
                else:
                    residual_dist = torch.clamp(target_dist - draft_dist * accept_prob, min=0)
                    residual_sum = residual_dist.sum()
                    if residual_sum < 1e-12:  # 數值穩定性
                        # 回退到 target distribution
                        residual_dist = target_dist
                        residual_sum = residual_dist.sum()
                    residual_dist = residual_dist / residual_sum
                    # 安全採樣 (處理可能的數值問題)
                    try:
                        resampled_token = torch.multinomial(residual_dist, 1).item()
                    except:
                        # 萬一 multinomial 失敗，回退到 argmax
                        resampled_token = torch.argmax(residual_dist).item()
                accepted_tokens.append(resampled_token)
                break  # rejection 後停止驗證後續 tokens
        
        # 4. 如果所有 gamma 個 tokens 都被接受，追加 target model 生成的下一個 token
        if len(accepted_tokens) == draft_count:
            next_token = self._sample_token(target_next_logits, self.temperature).item()
            accepted_tokens.append(next_token)
        
        # 5. 更新輸入序列
        new_tokens = torch.tensor([accepted_tokens], device=self.device)
        new_input_ids = torch.cat([input_ids, new_tokens], dim=1)
        new_attention_mask = torch.cat([attention_mask, torch.ones_like(new_tokens)], dim=1)
        
        return new_input_ids, accepted_draft_count, draft_count
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        eos_token_id: Optional[int] = None,
        verbose: bool = False,
        return_token_ids: bool = False
    ) -> Tuple[str, dict]:
        """生成文本並返回統計信息"""
        inputs = self.target_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True
        ).to(self.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        total_accepted_draft = 0
        total_draft_proposed = 0
        total_generated_tokens = 0
        steps = 0
        start_time = time.time()
        
        # 生成循環
        while total_generated_tokens < max_new_tokens:
            prev_len = input_ids.shape[1]
            input_ids, accepted_draft, draft_proposed = self._speculative_sampling_step(
                input_ids, attention_mask
            )
            attention_mask = torch.ones_like(input_ids)
            
            total_accepted_draft += accepted_draft
            total_draft_proposed += draft_proposed
            total_generated_tokens += (input_ids.shape[1] - prev_len)
            steps += 1
            
            # 檢查 EOS (僅當指定 eos_token_id 時)
            if eos_token_id is not None:
                new_tokens = input_ids[0, prev_len:]
                if eos_token_id in new_tokens:
                    # 找到 EOS 位置並截斷
                    eos_pos = (new_tokens == eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos_pos) > 0:
                        total_generated_tokens = prev_len - inputs["input_ids"].shape[1] + eos_pos[0].item() + 1
                        input_ids = input_ids[:, :prev_len + eos_pos[0].item() + 1]
                        break
            
            if verbose and steps % 5 == 0:
                current_accept_rate = total_accepted_draft / max(total_draft_proposed, 1)
                print(f"Step {steps}: accepted_draft={accepted_draft}/{draft_proposed}, "
                      f"cumulative accept rate={current_accept_rate:.2%}")
        
        # 準備輸出
        # 截斷超量 tokens（關鍵修正）
        if total_generated_tokens > max_new_tokens:
            extra = total_generated_tokens - max_new_tokens
            input_ids = input_ids[:, :-extra]
            total_generated_tokens = max_new_tokens
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = input_ids[0, prompt_len:prompt_len + total_generated_tokens]
        
        if return_token_ids:
            output = generated_ids.cpu()
        else:
            output = self.target_tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # 統計信息
        total_time = time.time() - start_time
        accept_rate = total_accepted_draft / max(total_draft_proposed, 1)
        tokens_per_second = total_generated_tokens / total_time if total_time > 0 else 0
        
        stats = {
            "total_accepted_draft": total_accepted_draft,
            "total_draft_proposed": total_draft_proposed,
            "accept_rate": accept_rate,
            "total_generated_tokens": total_generated_tokens,
            "steps": steps,
            "time_seconds": total_time,
            "tokens_per_second": tokens_per_second,
            "token_ids": generated_ids.cpu()
        }
        
        return output, stats


# ============ 測試程式碼 ============
if __name__ == "__main__":
    # 設定隨機種子確保可重現性
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # 1. 載入模型
    model_name = "gpt2"
    print(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # 2. 測試 1: draft = target (temperature=0.7)
    print("\n" + "="*70)
    print("TEST 1: Draft Model = Target Model (temperature=0.7, expect ~100% accept rate)")
    print("="*70)
    
    decoder_same = SpeculativeDecoder(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        draft_tokenizer=tokenizer,
        gamma=3,
        temperature=0.7,
        device="cpu"
    )
    
    prompt = "The future of AI is"
    print(f"\nPrompt: '{prompt}'")
    try:
        output, stats = decoder_same.generate(
            prompt,
            max_new_tokens=30,
            eos_token_id=tokenizer.eos_token_id,
            verbose=True
        )
        
        print(f"\nGenerated text: {output}")
        print(f"\nStatistics:")
        print(f"  Accept rate (draft tokens only): {stats['accept_rate']:.2%}")
        print(f"  Total draft tokens proposed: {stats['total_draft_proposed']}")
        print(f"  Total draft tokens accepted: {stats['total_accepted_draft']}")
        print(f"  Total tokens generated: {stats['total_generated_tokens']}")
        
        assert 0.95 <= stats['accept_rate'] <= 1.0, \
            f"Accept rate {stats['accept_rate']:.2%} out of expected range [95%, 100%]"
        print("\n✓ TEST 1 PASSED")
    except Exception as e:
        print(f"✗ TEST 1 FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # 3. 測試 2: 修正版 - 使用相同 vocab size 的隨機初始化 draft model
    print("\n" + "="*70)
    print("TEST 2: Randomly Initialized Draft Model (same vocab size)")
    print("="*70)
    
    try:
        # 動態創建相同 vocab size 的隨機模型
        config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_embd=256,    # 小型模型
            n_layer=4,
            n_head=4,
            n_positions=1024
        )
        draft_model = GPT2LMHeadModel(config)
        draft_model.apply(draft_model._init_weights)  # 隨機初始化
        
        decoder_diff = SpeculativeDecoder(
            target_model=model,
            target_tokenizer=tokenizer,
            draft_model=draft_model,
            draft_tokenizer=tokenizer,
            gamma=3,
            temperature=0.7,
            device="cpu"
        )
        
        output2, stats2 = decoder_diff.generate(
            prompt,
            max_new_tokens=30,
            eos_token_id=tokenizer.eos_token_id,
            verbose=False
        )
        
        print(f"Generated text: {output2[:60]}...")
        print(f"Accept rate: {stats2['accept_rate']:.2%}")
        print("\n✓ TEST 2 PASSED: Random draft model works without errors")
        
    except Exception as e:
        print(f"✗ TEST 2 FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # 4. 關鍵測試: temperature=0 時輸出必須與標準 greedy decoding 完全一致
    print("\n" + "="*70)
    print("TEST 3: DETERMINISTIC VALIDATION (temperature=0) - MUST MATCH EXACTLY")
    print("="*70)
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    decoder_det = SpeculativeDecoder(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.0,  # greedy decoding
        device="cpu"
    )
    
    spec_output, spec_stats = decoder_det.generate(
        prompt,
        max_new_tokens=30,
        eos_token_id=None,  # 禁用 EOS 確保生成恰好 30 tokens
        return_token_ids=True
    )
    
    # 標準 greedy decoding
    torch.manual_seed(42)
    standard_output = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=30,
        do_sample=False,
        eos_token_id=None,  # 禁用 EOS
        pad_token_id=tokenizer.eos_token_id
    )
    
    # 比較 token IDs (最嚴格的驗證)
    prompt_len = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
    standard_ids = standard_output[0, prompt_len:prompt_len+30].cpu()
    
    print(f"Prompt: '{prompt}'")
    print(f"\nSpeculative token IDs (first 15): {spec_output[:15].tolist()}")
    print(f"Standard token IDs    (first 15): {standard_ids[:15].tolist()}")
    
    if torch.equal(spec_output, standard_ids):
        print("\n✓✓✓ TEST 3 PASSED: TOKEN IDS MATCH EXACTLY (critical correctness validation) ✓✓✓")
    else:
        # 找出第一個差異
        min_len = min(len(spec_output), len(standard_ids))
        for i in range(min_len):
            if spec_output[i] != standard_ids[i]:
                print(f"\n✗ First difference at position {i}:")
                print(f"  Speculative: token_id={spec_output[i]}, text='{tokenizer.decode([spec_output[i]])}'")
                print(f"  Standard:    token_id={standard_ids[i]}, text='{tokenizer.decode([standard_ids[i]])}'")
                break
        # 檢查長度差異
        if len(spec_output) != len(standard_ids):
            print(f"\nLength mismatch: speculative={len(spec_output)}, standard={len(standard_ids)}")
        raise AssertionError("Token IDs must match exactly when temperature=0 and draft=target")
    
    # 5. 效能比較 (禁用 EOS 確保公平比較)
    print("\n" + "="*70)
    print("BONUS: Speed Comparison (temperature=0, EOS disabled for fair comparison)")
    print("="*70)
    
    # Speculative decoding
    torch.manual_seed(42)
    start = time.time()
    _, spec_stats = decoder_det.generate(
        prompt,
        max_new_tokens=50,
        eos_token_id=None,  # 關鍵：禁用 EOS
        verbose=False
    )
    spec_time = time.time() - start
    
    # Standard decoding
    torch.manual_seed(42)
    start = time.time()
    standard_output = model.generate(
        **tokenizer(prompt, return_tensors="pt"),
        max_new_tokens=50,
        do_sample=False,
        eos_token_id=None,  # 關鍵：禁用 EOS
        pad_token_id=tokenizer.eos_token_id
    )
    standard_time = time.time() - start
    
    # 驗證 token IDs 一致 (50 tokens)
    spec_ids = spec_stats["token_ids"][:50]  # 可能生成超過50，只取前50
    standard_ids = standard_output[0, prompt_len:prompt_len+50].cpu()
    
    print(f"Prompt: '{prompt}'")
    print(f"\nGenerated tokens (first 20 IDs):")
    print(f"  Speculative: {spec_ids[:20].tolist()}")
    print(f"  Standard:    {standard_ids[:20].tolist()}")
    
    if torch.equal(spec_ids, standard_ids):
        print("\n✓ Token IDs match exactly for 50 tokens")
    else:
        print("\n⚠ Token IDs differ (may indicate numerical instability)")
        # 找出第一個差異
        for i in range(50):
            if spec_ids[i] != standard_ids[i]:
                print(f"  First difference at position {i}: spec={spec_ids[i]}, standard={standard_ids[i]}")
                break
    
    print(f"\nStandard decoding time:    {standard_time:.4f}s (50 tokens)")
    print(f"Speculative decoding time: {spec_time:.4f}s ({spec_stats['total_generated_tokens']} tokens)")
    speedup = standard_time / spec_time if spec_time > 0 else 0
    print(f"Speedup: {speedup:.2f}x")
    print("\nNote: On CPU with small models, speculative decoding may be slower due to overhead.")
    print("Real speedup (1.5-3x) appears on GPU with large models (e.g., Llama-2-7B) and proper KV cache reuse.")