#!/usr/bin/env python3
"""
Speculative Decoding — KV Cache 版本
- KV Cache 增量計算，不重複計算已確認的 prefix
- Reject 時 rollback KV cache（截斷到正確長度）
- Attention mask 正確維護
- 所有原始測試完整保留
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Dict, Optional, List
import time
import numpy as np


def _truncate_kv_cache(past_key_values, max_len: int):
    """
    Truncate KV cache to max_len along the sequence dimension.
    
    KV cache 結構: tuple of (num_layers) tuples, each containing (key, value)
    key/value shape: (batch, num_heads, seq_len, head_dim)
    
    Reject 時，我們需要把 cache 截斷到 accepted 的長度。
    這就是 rollback 的核心操作。
    """
    if past_key_values is None:
        return None
    truncated = []
    for layer_kv in past_key_values:
        # layer_kv = (key_states, value_states)
        # shape: (batch, num_heads, seq_len, head_dim)
        k, v = layer_kv
        truncated.append((k[:, :, :max_len, :], v[:, :, :max_len, :]))
    return tuple(truncated)


def _get_kv_cache_len(past_key_values) -> int:
    """Get the sequence length stored in KV cache."""
    if past_key_values is None:
        return 0
    return past_key_values[0][0].shape[2]


class SpeculativeDecoderKVCache:
    """
    Speculative Decoding with KV Cache reuse and rollback on rejection.
    
    關鍵設計:
    1. Draft 階段: 用 draft model 的 KV cache 增量生成 gamma 個 token
    2. Verify 階段: 用 target model 一次 forward pass 驗證所有 draft tokens
    3. Rollback: reject 時截斷兩個 model 的 KV cache 到 accepted 長度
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
        self.target_model = target_model.to(device).eval()
        self.target_tokenizer = target_tokenizer
        self.draft_model = (draft_model if draft_model is not None else target_model)
        self.draft_model = self.draft_model.to(device).eval()
        self.gamma = gamma
        self.temperature = temperature
        
        # Are draft and target the same model object?
        # If so, they CANNOT share KV cache (would corrupt each other)
        self.same_model = (self.draft_model is self.target_model)
    
    @torch.no_grad()
    def _sample_token(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Sample a token from logits. Returns shape (1, 1)."""
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if temperature <= 1e-6:
            return torch.argmax(logits, dim=-1, keepdim=True)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    
    @torch.no_grad()
    def _get_distribution(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Get probability distribution from logits. Returns shape (vocab_size,)."""
        if logits.dim() == 2:
            logits = logits[0]
        if temperature <= 1e-6:
            dist = torch.zeros_like(logits)
            dist[torch.argmax(logits)] = 1.0
            return dist
        return F.softmax(logits / temperature, dim=-1)
    
    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor):
        """
        Prefill: 對 prompt 做完整 forward pass，建立初始 KV cache。
        
        Returns:
            draft_past: draft model 的 KV cache
            target_past: target model 的 KV cache  
            draft_last_logits: draft model 最後一個位置的 logits
            target_last_logits: target model 最後一個位置的 logits
        """
        # Draft model prefill
        draft_out = self.draft_model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True
        )
        draft_past = draft_out.past_key_values
        draft_last_logits = draft_out.logits[:, -1, :]
        
        # Target model prefill
        if self.same_model:
            # Same model — 需要獨立的 KV cache
            # 重新跑一次（因為 transformers 的 KV cache 是同一個 tensor，
            # 不能直接共用）
            target_out = self.target_model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True
            )
            target_past = target_out.past_key_values
            target_last_logits = target_out.logits[:, -1, :]
        else:
            target_out = self.target_model(
                input_ids=input_ids,
                use_cache=True,
                return_dict=True
            )
            target_past = target_out.past_key_values
            target_last_logits = target_out.logits[:, -1, :]
        
        return draft_past, target_past, draft_last_logits, target_last_logits
    
    @torch.no_grad()
    def _draft_generate(
        self,
        draft_past,
        first_token_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], object]:
        """
        Draft 階段: 用 KV cache 增量生成 gamma 個 tokens。
        
        每次只 forward 1 個 token（利用 KV cache），而不是整個序列。
        同時記錄每一步的 draft distribution（verify 時需要）。
        
        Args:
            draft_past: draft model 的 KV cache（包含到目前已確認的序列）
            first_token_logits: draft model 在 prefix 最後一個位置的 logits
        
        Returns:
            draft_tokens: (1, gamma) 生成的 draft tokens
            draft_distributions: list of gamma distributions（每個 shape: vocab_size）
            draft_past_after: draft 完成後的 KV cache
        """
        draft_tokens = []
        draft_distributions = []
        current_past = draft_past
        current_logits = first_token_logits  # shape: (1, vocab_size)
        
        for _ in range(self.gamma):
            # 記錄 draft distribution
            dist = self._get_distribution(current_logits, self.temperature)
            draft_distributions.append(dist)
            
            # Sample token
            token = self._sample_token(current_logits, self.temperature)  # (1, 1)
            draft_tokens.append(token)
            
            # Forward 只有這 1 個新 token，利用 KV cache
            # position_ids 不需要手動設，transformers 會從 past_key_values 推斷
            draft_out = self.draft_model(
                input_ids=token,
                past_key_values=current_past,
                use_cache=True,
                return_dict=True
            )
            current_past = draft_out.past_key_values
            current_logits = draft_out.logits[:, -1, :]  # (1, vocab_size)
        
        draft_tokens_tensor = torch.cat(draft_tokens, dim=1)  # (1, gamma)
        return draft_tokens_tensor, draft_distributions, current_past
    
    @torch.no_grad()
    def _target_verify(
        self,
        target_past,
        draft_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, object]:
        """
        Verify 階段: target model 一次 forward pass 驗證所有 draft tokens。
        
        這是 speculative decoding 加速的核心:
        target model 的一次 forward pass 可以並行計算 gamma 個位置的 logits，
        而不是逐個計算。在 GPU 上，這比 gamma 次 forward 快得多。
        
        Args:
            target_past: target model 的 KV cache
            draft_tokens: (1, gamma) draft tokens
        
        Returns:
            target_logits: (1, gamma+1, vocab_size) 
                - 前 gamma 個是驗證 draft tokens 的 logits
                - 最後 1 個是 bonus token 的 logits（如果全部 accept）
            target_past_after: target model 更新後的 KV cache
        
        注意: target_logits[:, i, :] 是給第 i 個 draft token 的分佈
              (即 prefix + draft_tokens[:i] 之後，下一個 token 的分佈)
        
        為什麼不需要包含一個 "anchor" token?
        因為 target_past 已經包含了 prefix 的 KV cache，
        而 draft_tokens[0] 就是 prefix 之後的第一個位置。
        
        target forward(draft_tokens) 會產生:
          logits[0] = P(·|prefix, draft_tokens[0])  → 用來驗證 draft_tokens[0]? 
          
        不對！logits[0] 是 draft_tokens[0] 這個位置的輸出，
        它預測的是 draft_tokens[0] 之後的 token。
        
        所以我們需要 target model 在 prefix 結尾的 logits 來驗證 draft_tokens[0]。
        但這個 logits 我們在 prefill 或上一輪結尾已經有了！
        
        正確的做法:
        我們把 "上一輪 target 的最後 logits" 存下來用於驗證 draft_tokens[0]，
        然後 forward draft_tokens 得到驗證 draft_tokens[1:] 和 bonus 的 logits。
        
        但更簡單的做法是: forward draft_tokens，得到 gamma 個 logits，
        這些 logits 分別對應 draft_tokens[1], draft_tokens[2], ..., bonus_token。
        然後用上一輪存的 logits 驗證 draft_tokens[0]。
        
        或者，我們可以把 target 也像 draft 一樣在上一輪結尾存 last_logits，
        這樣:
        - target_last_logits → 驗證 draft_tokens[0]
        - forward(draft_tokens) → logits[:, 0:-1, :] 驗證 draft_tokens[1:]
        - forward(draft_tokens) → logits[:, -1, :] 是 bonus token logits
        
        這就是我們的策略。但注意 forward 返回的 logits shape 是 (1, gamma, vocab),
        其中 logits[:, i, :] 是 draft_tokens[i] 位置的輸出 (預測下一個 token)。
        所以:
        - logits[:, 0, :] 預測 draft_tokens[1] → 用來驗證 draft_tokens[1] ✗
        
        等等，重新想。logits[:, i, :] 是位置 i 的 token attend 到 prefix + draft[:i+1] 
        之後的預測分佈。所以:
        - logits[:, 0, :] = P_target(·| prefix, draft[0]) → 驗證 draft[1]? 
          不，是用來驗證 draft[0] 嗎？
        
        在標準 causal LM 中:
        logits[:, i, :] = model 在位置 i 的輸出 = P(next_token | all tokens up to position i)
        
        如果 input 是 [A, B, C]，logits 是:
        logits[0] = P(·|A)       → 用來預測 B
        logits[1] = P(·|A,B)     → 用來預測 C  
        logits[2] = P(·|A,B,C)   → 用來預測下一個 token
        
        所以在我們的 case:
        past_key_values 包含 prefix = [t1...tn]
        input_ids = draft_tokens = [d1, d2, d3, d4, d5]
        
        logits[0] = P(·|prefix, d1) → 預測 d1 之後的 token → 驗證 d2
        logits[1] = P(·|prefix, d1, d2) → 驗證 d3
        ...
        logits[gamma-1] = P(·|prefix, d1...d_gamma) → bonus token
        
        而驗證 d1 需要 P(·|prefix)，這就是 target_last_logits（上一輪存的）!
        
        所以:
        verify_logits = [target_last_logits, logits[0], logits[1], ..., logits[gamma-2]]
                       → gamma 個 logits 分別驗證 gamma 個 draft tokens
        bonus_logits = logits[gamma-1]
                       → 用來 sample bonus token（如果全部 accept）
        """
        target_out = self.target_model(
            input_ids=draft_tokens,
            past_key_values=target_past,
            use_cache=True,
            return_dict=True
        )
        # logits shape: (1, gamma, vocab_size)
        target_logits = target_out.logits
        target_past_after = target_out.past_key_values
        
        return target_logits, target_past_after
    
    @torch.no_grad()
    def _speculative_sampling_step(
        self,
        input_ids: torch.Tensor,
        draft_past,
        target_past,
        target_last_logits: torch.Tensor,
        draft_last_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, int, int, object, object, torch.Tensor, torch.Tensor]:
        """
        一個完整的 speculative sampling step。
        
        流程:
        1. Draft: 用 draft KV cache 增量生成 gamma tokens
        2. Verify: 用 target model 一次 forward pass 驗證
        3. Accept/Reject: 按照 speculative sampling 演算法決定
        4. Rollback: reject 時截斷 KV cache
        
        Returns:
            new_input_ids: 更新後的完整序列
            accepted_draft_count: 被接受的 draft tokens 數量
            draft_count: 總共提議的 draft tokens 數量 (gamma)
            new_draft_past: rollback 後的 draft KV cache
            new_target_past: rollback 後的 target KV cache
            new_target_last_logits: 下一輪用的 target logits
            new_draft_last_logits: 下一輪用的 draft logits
        """
        prefix_len = input_ids.shape[1]
        
        # ========== 1. DRAFT: 增量生成 gamma tokens ==========
        draft_tokens, draft_distributions, draft_past_after_draft = \
            self._draft_generate(draft_past, draft_last_logits)
        # draft_tokens: (1, gamma)
        # draft_distributions: list of gamma distributions
        # draft_past_after_draft: KV cache 長度 = prefix_len + gamma
        
        draft_count = draft_tokens.shape[1]
        
        # ========== 2. VERIFY: target model 一次 forward pass ==========
        target_logits, target_past_after_verify = \
            self._target_verify(target_past, draft_tokens)
        # target_logits: (1, gamma, vocab_size)
        # target_past_after_verify: KV cache 長度 = prefix_len + gamma
        
        # 組裝驗證用的 logits:
        # verify_logits[i] 用來驗證 draft_tokens[i]
        # verify_logits[0] = target_last_logits (prefix 末尾, 上一輪存的)
        # verify_logits[1..gamma-1] = target_logits[:, 0..gamma-2, :]
        # bonus_logits = target_logits[:, gamma-1, :]
        
        # ========== 3. ACCEPT/REJECT ==========
        accepted_tokens = []
        accepted_draft_count = 0
        
        for i in range(draft_count):
            draft_token = draft_tokens[0, i].item()
            
            # Target distribution for this position
            if i == 0:
                target_dist = self._get_distribution(target_last_logits, self.temperature)
            else:
                target_dist = self._get_distribution(
                    target_logits[:, i - 1, :], self.temperature
                )
            
            # Draft distribution (已在 draft 階段記錄)
            draft_dist = draft_distributions[i]
            
            # Accept probability
            p = target_dist[draft_token].item()
            q = draft_dist[draft_token].item()
            
            if self.temperature <= 1e-6:
                # Deterministic: accept iff draft token == argmax of target
                accept = (draft_token == torch.argmax(target_dist).item())
            else:
                accept_prob = 1.0 if q < 1e-12 else min(1.0, p / (q + 1e-12))
                accept = (torch.rand(1, device=self.device).item() < accept_prob)
            
            if accept:
                accepted_tokens.append(draft_token)
                accepted_draft_count += 1
            else:
                # Rejected! Resample from adjusted distribution
                if self.temperature <= 1e-6:
                    resampled = torch.argmax(target_dist).item()
                else:
                    accept_prob_val = min(1.0, p / (q + 1e-12)) if q > 1e-12 else 1.0
                    residual = torch.clamp(target_dist - draft_dist * accept_prob_val, min=0)
                    if residual.sum() < 1e-12:
                        residual = target_dist
                    residual = residual / residual.sum()
                    resampled = torch.multinomial(residual, 1).item()
                accepted_tokens.append(resampled)
                break
        
        # ========== 4. BONUS TOKEN (if all accepted) ==========
        all_accepted = (len(accepted_tokens) == draft_count) and \
                       (accepted_draft_count == draft_count)
        
        if all_accepted:
            # All draft tokens accepted → sample bonus from target's last logits
            bonus_logits = target_logits[:, -1, :]  # P(·|prefix, d1...d_gamma)
            bonus_token = self._sample_token(bonus_logits, self.temperature).item()
            accepted_tokens.append(bonus_token)
        
        n_new = len(accepted_tokens)  # accepted_draft + (resampled or bonus)
        
        # ========== 5. ROLLBACK KV CACHE ==========
        # 
        # 這是最關鍵的部分！
        #
        # After draft+verify:
        #   draft  KV cache 長度 = prefix_len + gamma
        #   target KV cache 長度 = prefix_len + gamma
        #
        # 我們接受了 n_new 個 tokens:
        #   - 如果 all accepted: n_new = gamma + 1 (gamma draft + 1 bonus)
        #   - 如果 rejected at position i: n_new = i + 1 (i accepted + 1 resampled)
        #
        # 新的 prefix 長度 = prefix_len + n_new
        #
        # KV cache 應該包含到新 prefix 的倒數第二個 token 的 KV
        # （因為最後一個 token 的 KV 會在下一輪 forward 時計算）
        #
        # 不對！KV cache 應該包含到新 prefix 的最後一個 token。
        # 因為下一輪我們需要的是:
        #   - draft_last_logits: 新 prefix 最後一個 token 的 draft logits
        #   - target_last_logits: 新 prefix 最後一個 token 的 target logits
        # 
        # 但是我們可能沒有這些 logits！
        #
        # Case 1: All accepted (n_new = gamma + 1)
        #   accepted: d1...d_gamma, bonus
        #   draft  KV cache 有 prefix + d1...d_gamma 的 KV（長度 prefix_len + gamma）
        #   target KV cache 有 prefix + d1...d_gamma 的 KV（長度 prefix_len + gamma）
        #   
        #   新 prefix = old_prefix + d1...d_gamma + bonus
        #   新 prefix 長度 = prefix_len + gamma + 1
        #   
        #   但 KV cache 只到 prefix_len + gamma!
        #   需要對 bonus token 再做一次 forward 來更新 KV cache。
        #   
        #   draft: forward(bonus_token, draft_past_after_draft) → 新 draft KV + draft_last_logits
        #   target: KV cache 已經包含 bonus（因為 verify forward 已計算）?
        #     不，target forward 的 input 是 [d1...d_gamma]，所以 target KV 到 d_gamma。
        #     bonus token 還沒進 target KV cache。
        #     target: forward(bonus_token, target_past_after_verify) → 新 target KV + target_last_logits
        #
        # Case 2: Rejected at position i (n_new = i + 1)
        #   accepted: d1...d_i, resampled_token
        #   
        #   draft  KV cache 要截斷到 prefix_len + i + 1? 
        #     不，因為 resampled_token ≠ d_{i+1}，所以 d_{i+1} 之後的 KV 都是錯的。
        #     
        #     draft KV 中 prefix + d1...d_gamma 的 KV:
        #     - prefix + d1...d_i 是正確的（這些都被接受了）
        #     - d_{i+1} 開始是基於被 reject 的 token，所以是錯的
        #     
        #     但 resampled_token 取代了 d_{i+1} 的位置。
        #     所以 draft KV 應該截斷到 prefix_len + i（保留 prefix + d1...d_i）
        #     然後 forward resampled_token 來得到正確的 KV 和 logits。
        #     
        #   target KV 同理：截斷到 prefix_len + i，forward resampled_token。
        #   
        #   等一下，再想想。
        #   
        #   prefix + d1...d_i 被接受了，它們的 KV 在 draft/target cache 中都是正確的。
        #   resampled_token 是新的第 (i+1) 個 token。
        #   
        #   draft KV 截斷到 prefix_len + i（不包含 d_{i+1} 之後的錯誤 KV）
        #   forward(resampled_token, truncated_draft_past) 
        #     → 新的 draft KV (長度 prefix_len + i + 1) + draft_last_logits
        #   
        #   target KV: 同樣截斷到 prefix_len + i
        #   forward(resampled_token, truncated_target_past)
        #     → 新的 target KV (長度 prefix_len + i + 1) + target_last_logits
        #
        # 統一邏輯:
        #   n_accepted_draft = accepted_draft_count (不含 resampled/bonus)
        #   last_token = accepted_tokens[-1] (resampled 或 bonus)
        #   
        #   截斷 KV 到 prefix_len + n_accepted_draft
        #   forward last_token 來更新 KV cache 和得到 last_logits
        
        # 截斷長度 = prefix_len + accepted_draft_count
        # (保留 prefix + 被接受的 draft tokens 的 KV)
        truncate_len = prefix_len + accepted_draft_count
        
        new_draft_past = _truncate_kv_cache(draft_past_after_draft, truncate_len)
        new_target_past = _truncate_kv_cache(target_past_after_verify, truncate_len)
        
        # Forward 最後一個 token (resampled 或 bonus) 來更新 KV 和 logits
        last_token = torch.tensor([[accepted_tokens[-1]]], device=self.device)
        
        draft_out = self.draft_model(
            input_ids=last_token,
            past_key_values=new_draft_past,
            use_cache=True,
            return_dict=True
        )
        new_draft_past = draft_out.past_key_values
        new_draft_last_logits = draft_out.logits[:, -1, :]
        
        target_out = self.target_model(
            input_ids=last_token,
            past_key_values=new_target_past,
            use_cache=True,
            return_dict=True
        )
        new_target_past = target_out.past_key_values
        new_target_last_logits = target_out.logits[:, -1, :]
        
        # 構建新序列
        new_token_ids = torch.tensor([accepted_tokens], device=self.device)
        new_input_ids = torch.cat([input_ids, new_token_ids], dim=1)
        
        return (
            new_input_ids,
            accepted_draft_count,
            draft_count,
            new_draft_past,
            new_target_past,
            new_target_last_logits,
            new_draft_last_logits,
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
        
        # ===== Prefill: 建立初始 KV cache =====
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
            
            # Check EOS
            if eos_token_id is not None:
                new_tokens = input_ids[0, prev_len:]
                eos_pos = (new_tokens == eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    eos_idx = eos_pos[0].item()
                    input_ids = input_ids[:, :prev_len + eos_idx + 1]
                    total_generated = input_ids.shape[1] - prompt_len
                    # 截斷 KV cache 到 EOS 位置
                    cache_len = prev_len + eos_idx + 1
                    draft_past = _truncate_kv_cache(draft_past, cache_len)
                    target_past = _truncate_kv_cache(target_past, cache_len)
                    break
            
            if verbose and steps % 5 == 0:
                accept_rate = total_accepted / max(total_proposed, 1)
                speed = total_generated / (time.time() - start_time + 1e-6)
                print(f"Step {steps}: accepted={accepted}/{proposed}, "
                      f"accept_rate={accept_rate:.1%}, speed={speed:.1f} tok/s")
        
        # Truncate to exact max_new_tokens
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


# ============ Original Simple Implementation (for comparison) ============
class SpeculativeDecoderSimple:
    """Simple correct implementation (no KV cache reuse) - for correctness validation"""
    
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
        self.target_model = target_model.to(device).eval()
        self.target_tokenizer = target_tokenizer
        self.draft_model = (draft_model if draft_model is not None else target_model).to(device).eval()
        self.gamma = gamma
        self.temperature = temperature
    
    @torch.no_grad()
    def _sample_token(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if temperature <= 1e-6:
            return torch.argmax(logits, dim=-1, keepdim=True)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    
    @torch.no_grad()
    def _get_distribution(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if logits.dim() == 2:
            logits = logits[0]
        if temperature <= 1e-6:
            dist = torch.zeros_like(logits)
            dist[torch.argmax(logits)] = 1.0
            return dist
        return F.softmax(logits / temperature, dim=-1)
    
    @torch.no_grad()
    def _speculative_sampling_step(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        draft_sequence = input_ids
        draft_tokens = []
        
        for _ in range(self.gamma):
            outputs = self.draft_model(input_ids=draft_sequence, use_cache=False)
            next_token = self._sample_token(outputs.logits[:, -1, :], self.temperature)
            draft_tokens.append(next_token)
            draft_sequence = torch.cat([draft_sequence, next_token], dim=1)
        
        draft_tokens_tensor = torch.cat(draft_tokens, dim=1)
        draft_count = draft_tokens_tensor.size(1)
        
        verify_sequence = torch.cat([input_ids, draft_tokens_tensor], dim=1)
        target_outputs = self.target_model(input_ids=verify_sequence, use_cache=False)
        target_logits_full = target_outputs.logits
        
        input_len = input_ids.shape[1]
        target_logits_for_draft = target_logits_full[:, input_len-1:input_len+draft_count-1, :]
        target_logits_extra = target_logits_full[:, input_len+draft_count-1, :]
        
        accepted_tokens = []
        accepted_draft_count = 0
        
        for i in range(draft_count):
            draft_token = draft_tokens_tensor[0, i].item()
            target_dist = self._get_distribution(target_logits_for_draft[:, i, :], self.temperature)
            
            draft_verify_seq = torch.cat([input_ids, draft_tokens_tensor[:, :i]], dim=1)
            draft_outputs = self.draft_model(input_ids=draft_verify_seq, use_cache=False)
            draft_dist = self._get_distribution(draft_outputs.logits[:, -1, :], self.temperature)
            
            p = target_dist[draft_token].item() if draft_token < len(target_dist) else 0.0
            q = draft_dist[draft_token].item() if draft_token < len(draft_dist) else 0.0
            accept_prob = 1.0 if q < 1e-12 else min(1.0, p / (q + 1e-12))
            
            if self.temperature <= 1e-6:
                accept = (draft_token == torch.argmax(target_logits_for_draft[:, i, :]).item())
            else:
                accept = (torch.rand(1, device=self.device).item() < accept_prob)
            
            if accept:
                accepted_tokens.append(draft_token)
                accepted_draft_count += 1
            else:
                if self.temperature <= 1e-6:
                    resampled_token = torch.argmax(target_logits_for_draft[:, i, :]).item()
                else:
                    residual_dist = torch.clamp(target_dist - draft_dist * accept_prob, min=0)
                    if residual_dist.sum() < 1e-12:
                        residual_dist = target_dist
                    residual_dist = residual_dist / residual_dist.sum()
                    resampled_token = torch.multinomial(residual_dist, 1).item()
                accepted_tokens.append(resampled_token)
                break
        
        if len(accepted_tokens) == draft_count:
            next_token = self._sample_token(target_logits_extra, self.temperature).item()
            accepted_tokens.append(next_token)
        
        new_tokens = torch.tensor([accepted_tokens], device=self.device)
        new_input_ids = torch.cat([input_ids, new_tokens], dim=1)
        
        return new_input_ids, accepted_draft_count, draft_count
    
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
        
        total_accepted = 0
        total_proposed = 0
        total_generated = 0
        steps = 0
        start_time = time.time()
        
        while total_generated < max_new_tokens:
            prev_len = input_ids.shape[1]
            input_ids, accepted, proposed = self._speculative_sampling_step(input_ids)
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
                    total_generated = prev_len - inputs["input_ids"].shape[1] + eos_idx + 1
                    break
            
            if verbose and steps % 5 == 0:
                accept_rate = total_accepted / max(total_proposed, 1)
                speed = total_generated / (time.time() - start_time + 1e-6)
                print(f"Step {steps}: accepted={accepted}/{proposed}, "
                      f"accept_rate={accept_rate:.1%}, speed={speed:.1f} tok/s")
        
        prompt_len = inputs["input_ids"].shape[1]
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


# ============ Speed Comparison Helper ============
def benchmark_standard_decoding(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    device: str = "cuda"
) -> Tuple[str, Dict]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    
    start_time = time.time()
    if temperature <= 1e-6:
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    else:
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id
        )
    total_time = time.time() - start_time
    
    generated_ids = output[0, prompt_len:prompt_len + max_new_tokens]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    stats = {
        "time_seconds": total_time,
        "tokens_per_second": max_new_tokens / total_time,
        "total_tokens": max_new_tokens,
        "device": device
    }
    
    return output_text, stats


# ============ Main Test Code ============
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.empty_cache()
    
    model_name = "gpt2-medium"
    print(f"Loading model: {model_name} on {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ======================================================================
    # TEST 1: Correctness validation (draft = target) — KV Cache version
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 1: Correctness Validation — KV Cache (draft = target model)")
    print("="*70)
    
    decoder_kv = SpeculativeDecoderKVCache(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.7,
        device=device
    )
    
    prompt = "The future of AI is"
    print(f"Prompt: '{prompt}' | Device: {device}")
    
    output_kv, stats_kv = decoder_kv.generate(
        prompt,
        max_new_tokens=100,
        eos_token_id=tokenizer.eos_token_id,
        verbose=True
    )
    
    print(f"\n✓ Generated text: {output_kv[:100]}...")
    print(f"\nStatistics:")
    print(f"  Accept rate: {stats_kv['accept_rate']:.2%} (expected ~100% when draft=target)")
    print(f"  Total tokens: {stats_kv['total_generated_tokens']}")
    print(f"  Speed: {stats_kv['tokens_per_second']:.1f} tok/s")
    
    assert stats_kv['accept_rate'] > 0.95, \
        f"CRITICAL FAILURE: Accept rate {stats_kv['accept_rate']:.2%} << 95% when draft=target!"
    print("\n✓✓✓ TEST 1 PASSED: KV Cache algorithm correctness verified ✓✓✓")
    
    # ======================================================================
    # TEST 2: Deterministic validation (temperature=0) — KV Cache version
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 2: Deterministic Validation (temperature=0) — KV Cache")
    print("="*70)
    
    torch.manual_seed(42)
    decoder_det_kv = SpeculativeDecoderKVCache(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.0,
        device=device
    )
    
    _, spec_stats_kv = decoder_det_kv.generate(
        prompt,
        max_new_tokens=50,
        eos_token_id=None,
        verbose=False
    )
    spec_ids_kv = spec_stats_kv["token_ids"]
    
    torch.manual_seed(42)
    std_output = model.generate(
        **tokenizer(prompt, return_tensors="pt").to(device),
        max_new_tokens=50,
        do_sample=False,
        eos_token_id=None,
        pad_token_id=tokenizer.eos_token_id
    )
    std_ids = std_output[0, tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]:][:50].cpu()
    
    print(f"Speculative IDs (first 15): {spec_ids_kv[:15].tolist()}")
    print(f"Standard IDs    (first 15): {std_ids[:15].tolist()}")
    
    if torch.equal(spec_ids_kv, std_ids):
        print("\n✓✓✓ TEST 2 PASSED: KV CACHE TOKEN IDS MATCH EXACTLY ✓✓✓")
    else:
        print("\n✗ TEST 2 FAILED: Outputs differ!")
        for i in range(min(len(spec_ids_kv), len(std_ids))):
            if spec_ids_kv[i] != std_ids[i]:
                print(f"  Position {i}: spec={spec_ids_kv[i]}, std={std_ids[i]}")
                break
        raise AssertionError("Outputs must match exactly at temperature=0")
    
    # ======================================================================
    # TEST 3: SMALL DRAFT MODEL — KV Cache version
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 3: SMALL DRAFT MODEL (GPT-2) vs TARGET (GPT-2 Medium) — KV Cache")
    print("="*70)
    
    try:
        draft_model_name = "gpt2"
        print(f"Loading draft model: {draft_model_name} (124M params)")
        draft_model = AutoModelForCausalLM.from_pretrained(draft_model_name).to(device).eval()
        
        decoder_small_kv = SpeculativeDecoderKVCache(
            target_model=model,
            target_tokenizer=tokenizer,
            draft_model=draft_model,
            gamma=5,
            temperature=0.7,
            device=device
        )
        
        small_output_kv, small_stats_kv = decoder_small_kv.generate(
            prompt,
            max_new_tokens=100,
            eos_token_id=tokenizer.eos_token_id,
            verbose=True
        )
        
        print(f"\n✓ Generated text: {small_output_kv[:100]}...")
        print(f"\nStatistics:")
        print(f"  Accept rate: {small_stats_kv['accept_rate']:.1%}")
        print(f"  Total tokens: {small_stats_kv['total_generated_tokens']}")
        print(f"  Speed: {small_stats_kv['tokens_per_second']:.1f} tok/s")
        print(f"  Steps: {small_stats_kv['steps']}")
        
        assert 0.1 <= small_stats_kv['accept_rate'] <= 0.9, \
            f"Unexpected accept rate {small_stats_kv['accept_rate']:.1%}"
        print("\n✓✓✓ TEST 3 PASSED: Small draft model with KV cache works ✓✓✓")
        
    except Exception as e:
        print(f"\n✗ TEST 3 FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    
    # ======================================================================
    # TEST 4: KV Cache vs No-Cache — Speed Comparison
    # ======================================================================
    print("\n" + "="*70)
    print("TEST 4: SPEED COMPARISON — KV Cache vs No-Cache vs Standard")
    print("="*70)
    
    prompt_long = "Explain quantum computing in simple terms:"
    max_tokens = 200
    
    # Standard decoding
    print(f"\n[1] Running standard autoregressive decoding ({max_tokens} tokens)...")
    torch.manual_seed(123)
    std_text, std_stats = benchmark_standard_decoding(
        model, tokenizer, prompt_long, max_new_tokens=max_tokens,
        temperature=0.7, device=device
    )
    
    # KV Cache speculative (draft=target)
    print(f"[2] Running KV Cache speculative decoding (draft=target, gamma=5)...")
    torch.manual_seed(123)
    spec_kv = SpeculativeDecoderKVCache(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.7,
        device=device
    )
    spec_kv_text, spec_kv_stats = spec_kv.generate(
        prompt_long, max_new_tokens=max_tokens, eos_token_id=None, verbose=False
    )
    
    # No-cache speculative (draft=target)
    print(f"[3] Running NO-CACHE speculative decoding (draft=target, gamma=5)...")
    torch.manual_seed(123)
    spec_nocache = SpeculativeDecoderSimple(
        target_model=model,
        target_tokenizer=tokenizer,
        draft_model=model,
        gamma=5,
        temperature=0.7,
        device=device
    )
    spec_nocache_text, spec_nocache_stats = spec_nocache.generate(
        prompt_long, max_new_tokens=max_tokens, eos_token_id=None, verbose=False
    )
    
    # KV Cache speculative (small draft)
    small_draft_available = False
    try:
        print(f"[4] Running KV Cache speculative decoding (small draft, gamma=5)...")
        torch.manual_seed(123)
        spec_kv_small = SpeculativeDecoderKVCache(
            target_model=model,
            target_tokenizer=tokenizer,
            draft_model=draft_model,
            gamma=5,
            temperature=0.7,
            device=device
        )
        spec_kv_small_text, spec_kv_small_stats = spec_kv_small.generate(
            prompt_long, max_new_tokens=max_tokens, eos_token_id=None, verbose=False
        )
        small_draft_available = True
    except:
        print("  (Small draft model unavailable)")
    
    # Results
    print("\n" + "-"*70)
    print("SPEED COMPARISON RESULTS")
    print("-"*70)
    
    print(f"\n{'Method':<45} {'Time':>8} {'Tok/s':>10} {'Accept':>8} {'Steps':>6}")
    print("-"*80)
    
    print(f"{'Standard autoregressive':<45} "
          f"{std_stats['time_seconds']:>7.3f}s "
          f"{std_stats['tokens_per_second']:>9.1f} "
          f"{'—':>8} "
          f"{max_tokens:>6}")
    
    print(f"{'Speculative NO CACHE (draft=target)':<45} "
          f"{spec_nocache_stats['time_seconds']:>7.3f}s "
          f"{spec_nocache_stats['tokens_per_second']:>9.1f} "
          f"{spec_nocache_stats['accept_rate']:>7.1%} "
          f"{spec_nocache_stats['steps']:>6}")
    
    speedup_kv = std_stats['time_seconds'] / spec_kv_stats['time_seconds']
    print(f"{'Speculative KV CACHE (draft=target)':<45} "
          f"{spec_kv_stats['time_seconds']:>7.3f}s "
          f"{spec_kv_stats['tokens_per_second']:>9.1f} "
          f"{spec_kv_stats['accept_rate']:>7.1%} "
          f"{spec_kv_stats['steps']:>6}")
    
    speedup_nocache = std_stats['time_seconds'] / spec_nocache_stats['time_seconds']
    kv_vs_nocache = spec_nocache_stats['time_seconds'] / spec_kv_stats['time_seconds']
    
    print(f"\n  KV Cache vs Standard:  {speedup_kv:.2f}x {'faster' if speedup_kv > 1 else 'slower'}")
    print(f"  No-Cache vs Standard:  {speedup_nocache:.2f}x {'faster' if speedup_nocache > 1 else 'slower'}")
    print(f"  KV Cache vs No-Cache:  {kv_vs_nocache:.2f}x faster")
    
    if small_draft_available:
        speedup_kv_small = std_stats['time_seconds'] / spec_kv_small_stats['time_seconds']
        print(f"\n{'Speculative KV CACHE (small draft)':<45} "
              f"{spec_kv_small_stats['time_seconds']:>7.3f}s "
              f"{spec_kv_small_stats['tokens_per_second']:>9.1f} "
              f"{spec_kv_small_stats['accept_rate']:>7.1%} "
              f"{spec_kv_small_stats['steps']:>6}")
        print(f"  Small draft KV vs Standard: {speedup_kv_small:.2f}x "
              f"{'faster' if speedup_kv_small > 1 else 'slower'}")
    
    # ======================================================================
    # Educational Summary
    # ======================================================================
    print("\n" + "="*70)
    print("KV CACHE ROLLBACK — HOW IT WORKS")
    print("="*70)
