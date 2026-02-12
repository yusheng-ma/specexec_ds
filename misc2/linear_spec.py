#!/usr/bin/env python3
"""
Pure hand-coded Speculative Decoding (no HF GenerationConfig)
- Draft: DeepSeek-V2-Lite AWQ on GPU0
- Target: DeepSeek-V2-Lite on GPU0~3 (no offload)
"""

import os
import sys
import torch
import time
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Tuple, Dict, Optional

# ==============================
# 1. 核心 Speculative Decoding 類別 (手刻版)
# ==============================
class HandCodedSpeculativeDecoder:
    def __init__(
        self,
        draft_model: torch.nn.Module,
        target_model: torch.nn.Module,
        tokenizer,
        draft_device: torch.device = torch.device("cuda:0"),
        max_draft_tokens: int = 5,
        gamma_schedule: str = "adaptive",  # "fixed" or "adaptive"
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        self.draft_model = draft_model
        self.target_model = target_model
        self.tokenizer = tokenizer
        self.draft_device = draft_device
        self.max_draft_tokens = max_draft_tokens
        self.gamma_schedule = gamma_schedule
        self.temperature = temperature
        self.top_p = top_p
        
        # 狀態追蹤
        self.acceptance_rate = 0.0
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0
        self.iteration_stats = []
        
        # 確保模型在評估模式
        self.draft_model.eval()
        self.target_model.eval()
        
        # 驗證裝置配置
        draft_dev = next(self.draft_model.parameters()).device
        target_devices = set(p.device for p in self.target_model.parameters())
        print(f"✅ Draft model device: {draft_dev}")
        print(f"✅ Target model devices: {sorted(str(d) for d in target_devices)}")

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0
    ) -> Tuple[int, float]:
        """手刻採樣：temperature + top-p nucleus sampling"""
        logits = logits[:, -1, :] / temperature
        
        # Top-p 過濾
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = -float('inf')
        
        # 採樣
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        log_prob = torch.log(probs[0, next_token]).item()
        
        return next_token, log_prob

    def _verify_tokens(
        self,
        input_ids: torch.Tensor,
        candidate_tokens: List[int],
        draft_logprobs: List[float],
        target_past: Optional[Tuple] = None
    ) -> Tuple[List[int], List[float], int, Optional[Tuple]]:
        """
        驗證草稿 tokens 的核心邏輯 (手刻版)
        返回: (accepted_tokens, accepted_logprobs, num_accepted, updated_target_past)
        """
        # 準備 target model 輸入: [original prompt + candidate tokens]
        candidate_tensor = torch.tensor([candidate_tokens], device=input_ids.device)
        verify_input = torch.cat([input_ids, candidate_tensor], dim=1)
        
        # 構建 attention mask
        verify_attention_mask = torch.ones(
            (1, verify_input.shape[1]), 
            device=input_ids.device, 
            dtype=torch.long
        )
        
        # Target model 前向傳播 (一次驗證所有候選 tokens)
        with torch.no_grad():
            target_outputs = self.target_model(
                verify_input,
                attention_mask=verify_attention_mask,
                past_key_values=target_past
            )
            target_logits = target_outputs.logits
            new_past = target_outputs.past_key_values
        
        accepted_tokens = []
        accepted_logprobs = []
        num_accepted = 0
        
        # 逐 token 驗證 (從第一個草稿 token 開始)
        for i, draft_token in enumerate(candidate_tokens):
            # 取得 target model 對位置 i 的預測分佈 (注意索引: prompt_len + i)
            prompt_len = input_ids.shape[1]
            target_dist = torch.softmax(
                target_logits[0, prompt_len + i - 1, :] / self.temperature, 
                dim=-1
            )
            
            # 計算接受機率 (modified rejection sampling)
            draft_prob = torch.exp(torch.tensor(draft_logprobs[i]))
            target_prob = target_dist[draft_token]
            accept_prob = min(1.0, (target_prob + 1e-10) / (draft_prob + 1e-10))  # 避免除零
            
            # 決定是否接受
            if torch.rand(1).item() < accept_prob:
                accepted_tokens.append(draft_token)
                accepted_logprobs.append(torch.log(target_dist[draft_token]).item())
                num_accepted += 1
            else:
                # 重採樣: 從修正分佈中取樣
                resample_dist = target_dist.clone()
                resample_dist[draft_token] = 0
                if resample_dist.sum() > 0:
                    resample_dist = resample_dist / resample_dist.sum()
                else:
                    # 安全回退: 使用原始分佈
                    resample_dist = torch.softmax(
                        target_logits[0, prompt_len + i - 1, :] / self.temperature, 
                        dim=-1
                    )
                resampled_token = torch.multinomial(resample_dist, 1).item()
                
                accepted_tokens.append(resampled_token)
                accepted_logprobs.append(torch.log(resample_dist[resampled_token]).item())
                num_accepted += 1
                break  # 遇到拒絕即停止驗證後續草稿 tokens
        
        # 若全部接受，額外生成一個 token (speculative decoding 關鍵)
        if num_accepted == len(candidate_tokens):
            next_token, next_logprob = self._sample_next_token(
                target_logits[:, -1:, :], 
                temperature=self.temperature,
                top_p=self.top_p
            )
            accepted_tokens.append(next_token)
            accepted_logprobs.append(next_logprob)
            num_accepted += 1
        
        # 裁剪 past_key_values 以保留有效部分 (只保留到最後接受的 token)
        # 注意: 這裡需要根據實際接受的 token 數量裁剪 KV cache
        # 簡化處理: 直接使用 new_past (因為我們只關心最後狀態)
        # 實際生產環境需要精確裁剪以節省記憶體
        return accepted_tokens, accepted_logprobs, num_accepted, new_past

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        verbose: bool = False
    ) -> Dict:
        """主生成迴圈 (完全手刻)"""
        # 編碼輸入
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.draft_device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        
        generated_tokens = []
        total_time = 0.0
        iterations = 0
        
        # Prefill 階段: 兩模型同步處理初始 prompt
        with torch.no_grad():
            # Draft model prefill (GPU0)
            draft_outputs = self.draft_model(input_ids, attention_mask=attention_mask)
            draft_past = draft_outputs.past_key_values
            
            # Target model prefill (分散式)
            target_outputs = self.target_model(input_ids, attention_mask=attention_mask)
            target_past = target_outputs.past_key_values
        
        # 生成迴圈
        while len(generated_tokens) < max_new_tokens:
            iter_start = time.time()
            iterations += 1
            
            # ===== STEP 1: Draft model 生成草稿 tokens =====
            draft_input_ids = input_ids[:, -1:].clone()  # last token
            draft_attention_mask = attention_mask.clone()
            draft_tokens = []
            draft_logprobs = []
            
            # 動態調整草稿長度 (adaptive gamma)
            if self.gamma_schedule == "adaptive":
                gamma = max(1, min(
                    self.max_draft_tokens,
                    int(3 + 2 * max(0.1, self.acceptance_rate))  # 避免初期接受率為0
                ))
            else:
                gamma = self.max_draft_tokens
            
            # 生成 gamma 個草稿 tokens
            current_past = draft_past
            for _ in range(gamma):
                with torch.no_grad():
                    draft_outputs = self.draft_model(
                        draft_input_ids,
                        attention_mask=draft_attention_mask,
                        past_key_values=current_past
                    )
                
                next_token, logprob = self._sample_next_token(
                    draft_outputs.logits,
                    temperature=self.temperature,
                    top_p=self.top_p
                )
                
                draft_tokens.append(next_token)
                draft_logprobs.append(logprob)
                
                # 準備下一次迭代
                draft_input_ids = torch.tensor([[next_token]], device=self.draft_device)
                draft_attention_mask = torch.cat([
                    draft_attention_mask,
                    torch.ones((1, 1), device=self.draft_device)
                ], dim=1)
                current_past = draft_outputs.past_key_values
            
            self.total_draft_tokens += len(draft_tokens)
            
            # ===== STEP 2: Target model 驗證草稿 tokens =====
            accepted_tokens, accepted_logprobs, num_accepted, target_past = self._verify_tokens(
                input_ids,
                draft_tokens,
                draft_logprobs,
                target_past=target_past
            )
            
            self.total_accepted_tokens += num_accepted
            self.acceptance_rate = self.total_accepted_tokens / max(1, self.total_draft_tokens)
            
            # ===== STEP 3: 更新狀態 =====
            generated_tokens.extend(accepted_tokens)
            input_ids = torch.cat([
                input_ids,
                torch.tensor([accepted_tokens], device=input_ids.device)
            ], dim=1)
            
            attention_mask = torch.cat([
                attention_mask,
                torch.ones((1, len(accepted_tokens)), device=attention_mask.device)
            ], dim=1)
            
            # 更新 draft past_key_values (使用最後接受的 token 重建狀態)
            with torch.no_grad():
                # 只用最後一個接受的 token 重建 draft KV cache
                draft_outputs = self.draft_model(
                    input_ids[:, -1:],
                    attention_mask=attention_mask[:, -1:],
                    past_key_values=None  # 重算最後 token 的 KV (簡化)
                )
                draft_past = draft_outputs.past_key_values
            
            # 迴圈統計
            iter_time = time.time() - iter_start
            total_time += iter_time
            tokens_per_iter = len(accepted_tokens)
            tokens_per_sec = tokens_per_iter / iter_time if iter_time > 0 else 0
            
            self.iteration_stats.append({
                "iter": iterations,
                "draft_tokens": len(draft_tokens),
                "accepted_tokens": num_accepted,
                "acceptance_rate": num_accepted / max(1, len(draft_tokens)),
                "time_sec": iter_time,
                "tokens_per_sec": tokens_per_sec,
                "gamma": gamma
            })
            
            if verbose:
                print(f"[Iter {iterations:3d}] γ={gamma} | Draft: {len(draft_tokens):2d} | "
                      f"Accepted: {num_accepted:2d} | Rate: {num_accepted/max(1,len(draft_tokens)):.0%} | "
                      f"Speed: {tokens_per_sec:5.1f} tok/s | Total: {len(generated_tokens):4d}/{max_new_tokens}")
            
            # 檢查停止條件
            if len(generated_tokens) >= max_new_tokens:
                break
            if input_ids.shape[1] > 4096:  # 長度限制
                print("⚠️  Sequence length exceeded 4096, stopping generation")
                break
        
        # ===== 生成結果 =====
        output_text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        # 計算整體統計
        overall_acceptance = self.total_accepted_tokens / max(1, self.total_draft_tokens)
        total_tokens = len(generated_tokens)
        avg_tokens_per_iter = total_tokens / max(1, iterations)
        avg_speed = total_tokens / total_time if total_time > 0 else 0
        
        return {
            "text": output_text,
            "generated_tokens": generated_tokens,
            "total_tokens": total_tokens,
            "iterations": iterations,
            "acceptance_rate": overall_acceptance,
            "avg_tokens_per_iter": avg_tokens_per_iter,
            "speed": avg_speed,
            "time_sec": total_time,
            "iteration_stats": self.iteration_stats
        }

# ==============================
# 2. 模型載入函數 (符合您的需求)
# ==============================
def load_models(
    draft_model_path: str = "TechxGenus/DeepSeek-V2-Lite-AWQ",
    target_model_path: str = "deepseek-ai/DeepSeek-V2-Lite",
    draft_device: str = "cuda:0",
    target_devices: List[str] = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
):
    """載入 draft (AWQ) 和 target (原始) 模型到指定裝置"""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(target_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # ===== 載入 Draft Model (AWQ) 到 GPU0 =====
    print(f"Loading draft model (AWQ) to {draft_device}...")
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_model_path,
        torch_dtype=torch.float16,
        device_map={"": draft_device},  # 強制單一 GPU
        trust_remote_code=True,
        use_safetensors=True
    )
    torch.cuda.empty_cache()
    draft_mem = torch.cuda.memory_allocated(draft_device) / 1024**3
    print(f"✅ Draft model loaded on {draft_device} | Mem: {draft_mem:.2f}GB")
    
    # ===== 載入 Target Model 到多 GPU (無 offload) =====
    print(f"Loading target model to {target_devices}...")
    
    # 計算每卡記憶體分配 (假設每卡 20GB)
    max_memory = {i: "20GB" for i in range(len(target_devices))}
    
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.float16,
        device_map="auto",  # accelerate 會自動分配層到多 GPU
        max_memory=max_memory,
        trust_remote_code=True,
        use_safetensors=True
    )
    
    # 驗證裝置分配
    devices_used = set()
    for name, param in target_model.named_parameters():
        devices_used.add(param.device)
    
    # 修復排序問題: 將 torch.device 轉為字串再排序
    sorted_devices = sorted(str(d) for d in devices_used)
    
    # 檢查是否成功分散到多 GPU
    if len(sorted_devices) < 2:
        print(f"⚠️  WARNING: Target model only loaded on {len(sorted_devices)} GPU(s): {sorted_devices}")
        print("   This may indicate insufficient GPU memory. Consider:")
        print("   - Reducing max_memory values")
        print("   - Using fewer GPUs")
        print("   - Checking available GPU memory with 'nvidia-smi'")
    else:
        print(f"✅ Target model distributed across {len(sorted_devices)} GPUs: {sorted_devices}")
    
    # 計算總參數量
    total_params = sum(p.numel() for p in target_model.parameters()) / 1e9
    print(f"   Total parameters: {total_params:.1f}B")
    
    # 顯示每 GPU 記憶體使用
    for dev_str in sorted_devices:
        dev_idx = int(dev_str.split(':')[-1])
        mem_gb = torch.cuda.memory_allocated(f"cuda:{dev_idx}") / 1024**3
        print(f"   GPU {dev_idx}: {mem_gb:.2f}GB used")
    
    return draft_model, target_model, tokenizer

# ==============================
# 3. 主程式
# ==============================
def main():
    parser = argparse.ArgumentParser(description="Hand-coded Speculative Decoding")
    parser.add_argument("--prompt", type=str, default="Explain quantum entanglement in simple terms.")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_draft_tokens", type=int, default=5)
    parser.add_argument("--gamma_schedule", type=str, default="adaptive", choices=["fixed", "adaptive"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    
    # 設定隨機種子
    torch.manual_seed(42)
    
    # 載入模型
    draft_model, target_model, tokenizer = load_models(
        draft_device="cuda:0",
        target_devices=["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    )
    
    # 建立解碼器
    decoder = HandCodedSpeculativeDecoder(
        draft_model=draft_model,
        target_model=target_model,
        tokenizer=tokenizer,
        draft_device=torch.device("cuda:0"),
        max_draft_tokens=args.max_draft_tokens,
        gamma_schedule=args.gamma_schedule,
        temperature=args.temperature,
        top_p=args.top_p
    )
    
    # 生成
    print("\n" + "="*80)
    print("Prompt:")
    print(args.prompt)
    print("="*80 + "\n")
    
    start_time = time.time()
    result = decoder.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        verbose=args.verbose
    )
    total_time = time.time() - start_time
    
    # 顯示結果
    print("\n" + "="*80)
    print("Generated Text:")
    print(result["text"])
    print("="*80)
    
    # 顯示統計
    print("\n📊 Performance Summary:")
    print(f"  Total tokens generated: {result['total_tokens']}")
    print(f"  Total time: {total_time:.2f} sec")
    print(f"  Overall speed: {result['speed']:.2f} tokens/sec")
    print(f"  Iterations: {result['iterations']}")
    print(f"  Avg tokens/iter: {result['avg_tokens_per_iter']:.2f}")
    print(f"  Overall acceptance rate: {result['acceptance_rate']:.2%}")
    
    # 顯示最後 5 次迭代細節
    if args.verbose and len(result['iteration_stats']) > 0:
        print("\n📈 Last 5 iterations:")
        for stat in result['iteration_stats'][-5:]:
            print(f"  Iter {stat['iter']:3d}: γ={stat['gamma']} | "
                  f"Draft={stat['draft_tokens']:2d} | Accepted={stat['accepted_tokens']:2d} | "
                  f"Rate={stat['acceptance_rate']:.0%} | "
                  f"Speed={stat['tokens_per_sec']:5.1f} tok/s")

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["ACCELERATE_DISABLE_RICH"] = "1"  # 避免 rich 輸出干擾
    torch.set_grad_enabled(False)  # 推理模式
    main()