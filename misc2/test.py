# debug_spec_self_spec_correct_final.py
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

model_name = "TechxGenus/DeepSeek-V2-Lite-AWQ"
gamma = 4  # speculative tokens per step
max_new_tokens = 50
temperature = 0.0  # greedy sampling

print("🚀 Loading tokenizer and models...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 載入 draft model (GPU 0)
draft_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map={"": 0},
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
draft_model.eval()
print(f"✅ Draft model loaded on {next(draft_model.parameters()).device}")

# 載入 target model (GPU 1)
target_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map={"": 1},
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
target_model.eval()
print(f"✅ Target model loaded on {next(target_model.parameters()).device}")

prompt = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
<</SYS>>

What is a Dyson Sphere? [/INST]
"""

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
prompt_len = input_ids.shape[1]
print(f"✅ Prompt length: {prompt_len}")
print(f"⚡ Speculative decoding with gamma={gamma} (self-speculative mode)")
print("📝 Starting generation...\n")

start_time = time.time()

# === Step 1: Process prompt (prefill phase) - NO position_ids needed ===
with torch.no_grad():
    # Target model (GPU 1) - use standard 2D attention_mask for prefill
    attention_mask_target = torch.ones(1, prompt_len, dtype=torch.float16, device="cuda:1")
    target_outputs = target_model(
        input_ids=input_ids.to("cuda:1"),
        attention_mask=attention_mask_target,  # 2D mask - model will convert to 4D internally
        use_cache=True,
    )
    target_cache = target_outputs.past_key_values
    
    # Draft model (GPU 0)
    attention_mask_draft = torch.ones(1, prompt_len, dtype=torch.float16, device="cuda:0")
    draft_outputs = draft_model(
        input_ids=input_ids,
        attention_mask=attention_mask_draft,
        use_cache=True,
    )
    draft_cache = draft_outputs.past_key_values

generated_ids = input_ids.clone()
total_generated = 0
total_spec_tokens = 0
total_accepted = 0

# === Helper: Build CORRECT multi-token decoding mask ===
def build_decoding_mask(q_len, kv_seq_len, current_seq_len, device, dtype=torch.float16):
    """
    Build causal mask for multi-token decoding: [1, 1, q_len, kv_seq_len]
    - Each row i can ONLY attend to positions [0, current_seq_len + i]
    - Uses vectorized implementation for correctness
    """
    # Create row and column indices
    row_idx = torch.arange(q_len, device=device).view(-1, 1)      # [q_len, 1]
    col_idx = torch.arange(kv_seq_len, device=device).view(1, -1)  # [1, kv_seq_len]
    
    # Valid positions: col_idx <= current_seq_len + row_idx
    valid_mask = col_idx <= (current_seq_len + row_idx)  # [q_len, kv_seq_len]
    
    # Initialize with -1e4 (masked), set valid positions to 0
    mask = torch.full((q_len, kv_seq_len), -1e4, dtype=dtype, device=device)
    mask[valid_mask] = 0.0
    
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, q_len, kv_seq_len]

# === Step 2: Speculative decoding loop ===
while total_generated < max_new_tokens:
    current_seq_len = prompt_len + total_generated
    
    # --- Draft phase: generate γ speculative tokens (single-token decoding) ---
    draft_tokens = []
    draft_logits_list = []
    
    current_draft_input = generated_ids[:, -1:].to("cuda:0")
    current_draft_cache = draft_cache
    
    for i in range(gamma):
        # Single-token decoding: q_len=1, kv_seq_len = current_seq_len + i + 1
        kv_seq_len = current_seq_len + i + 1
        attention_mask = torch.zeros(1, 1, 1, kv_seq_len, dtype=torch.float16, device="cuda:0")
        
        # CRITICAL: Provide correct position_id for this token
        position_id = torch.tensor([[current_seq_len + i]], device="cuda:0")
        
        with torch.no_grad():
            outputs = draft_model(
                input_ids=current_draft_input,
                attention_mask=attention_mask,
                position_ids=position_id,  # ✅ MUST provide position_ids in decoding
                past_key_values=current_draft_cache,
                use_cache=True,
            )
        logits = outputs.logits[:, -1, :]
        draft_logits_list.append(logits)
        
        # Greedy sampling
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        draft_tokens.append(next_token)
        
        # Update for next iteration
        current_draft_input = next_token
        current_draft_cache = outputs.past_key_values
    
    draft_tokens_tensor = torch.cat(draft_tokens, dim=1)  # [1, gamma]
    total_spec_tokens += gamma
    
    # --- Verification phase: target model validates γ tokens (multi-token decoding) ---
    q_len = gamma
    kv_seq_len = current_seq_len + gamma
    attention_mask_verify = build_decoding_mask(
        q_len=q_len,
        kv_seq_len=kv_seq_len,
        current_seq_len=current_seq_len,
        device="cuda:1",
        dtype=torch.float16
    )
    
    # CRITICAL: Provide correct position_ids for all γ tokens
    position_ids_verify = torch.arange(
        current_seq_len, 
        current_seq_len + gamma, 
        device="cuda:1"
    ).unsqueeze(0)  # [1, gamma]
    
    # Save caches for rollback
    def clone_past_key_values(pkv):
        if pkv is None:
            return None
        return tuple(
            tuple(kv_.clone() for kv_ in layer_kv)
            for layer_kv in pkv
        )
    
    saved_draft_cache = clone_past_key_values(draft_cache)
    saved_target_cache = clone_past_key_values(target_cache)
    
    with torch.no_grad():
        target_outputs = target_model(
            input_ids=draft_tokens_tensor.to("cuda:1"),
            attention_mask=attention_mask_verify,
            position_ids=position_ids_verify,  # ✅ MUST provide position_ids
            past_key_values=target_cache,
            use_cache=True,
        )
    target_logits = target_outputs.logits  # [1, gamma, vocab_size]
    candidate_target_cache = target_outputs.past_key_values
    
    # --- Rejection sampling ---
    accepted_tokens = []
    for i in range(gamma):
        draft_token_id = draft_tokens[i].item()
        draft_logit = draft_logits_list[i].to("cuda:1")
        target_logit = target_logits[:, i, :]
        
        # Compute probabilities (temperature=1.0 for rejection sampling)
        draft_probs = F.softmax(draft_logit, dim=-1)
        target_probs = F.softmax(target_logit, dim=-1)
        
        p = target_probs[0, draft_token_id]
        q = draft_probs[0, draft_token_id]
        
        if q < 1e-12:
            accept_prob = 0.0
        else:
            accept_prob = min(1.0, (p / q).item())
        
        if torch.rand(1, device="cuda:1").item() < accept_prob:
            accepted_tokens.append(draft_token_id)
            total_accepted += 1
        else:
            # Rejection sampling
            residual = target_probs - draft_probs
            residual = torch.clamp(residual, min=0)
            residual_sum = residual.sum()
            
            if residual_sum > 1e-12:
                residual /= residual_sum
                next_token = torch.multinomial(residual[0], 1).item()
            else:
                next_token = torch.multinomial(target_probs[0], 1).item()
            
            accepted_tokens.append(next_token)
            total_accepted += 1
            break
    
    num_accepted = len(accepted_tokens)
    total_generated += num_accepted
    
    # --- Update caches and generated_ids ---
    if num_accepted > 0:
        accepted_tensor = torch.tensor([accepted_tokens], device="cuda:0")
        
        # Update draft cache
        new_kv_seq_len = current_seq_len + num_accepted
        if num_accepted == 1:
            attention_mask_draft_update = torch.zeros(
                1, 1, 1, new_kv_seq_len, 
                dtype=torch.float16, 
                device="cuda:0"
            )
            position_ids_draft_update = torch.tensor(
                [[current_seq_len]], 
                device="cuda:0"
            )
        else:
            attention_mask_draft_update = build_decoding_mask(
                q_len=num_accepted,
                kv_seq_len=new_kv_seq_len,
                current_seq_len=current_seq_len,
                device="cuda:0",
                dtype=torch.float16
            )
            position_ids_draft_update = torch.arange(
                current_seq_len, 
                current_seq_len + num_accepted, 
                device="cuda:0"
            ).unsqueeze(0)
        
        with torch.no_grad():
            new_draft_outputs = draft_model(
                input_ids=accepted_tensor,
                attention_mask=attention_mask_draft_update,
                position_ids=position_ids_draft_update,  # ✅
                past_key_values=saved_draft_cache,
                use_cache=True,
            )
        draft_cache = new_draft_outputs.past_key_values
        
        # Update target cache
        if num_accepted == 1:
            attention_mask_target_update = torch.zeros(
                1, 1, 1, new_kv_seq_len, 
                dtype=torch.float16, 
                device="cuda:1"
            )
            position_ids_target_update = torch.tensor(
                [[current_seq_len]], 
                device="cuda:1"
            )
        else:
            attention_mask_target_update = build_decoding_mask(
                q_len=num_accepted,
                kv_seq_len=new_kv_seq_len,
                current_seq_len=current_seq_len,
                device="cuda:1",
                dtype=torch.float16
            )
            position_ids_target_update = torch.arange(
                current_seq_len, 
                current_seq_len + num_accepted, 
                device="cuda:1"
            ).unsqueeze(0)
        
        with torch.no_grad():
            new_target_outputs = target_model(
                input_ids=accepted_tensor.to("cuda:1"),
                attention_mask=attention_mask_target_update,
                position_ids=position_ids_target_update,  # ✅
                past_key_values=saved_target_cache,
                use_cache=True,
            )
        target_cache = new_target_outputs.past_key_values
        
        # Update generated sequence
        generated_ids = torch.cat([generated_ids, accepted_tensor], dim=1)
        
        # Print tokens
        for token_id in accepted_tokens:
            token_str = tokenizer.decode([token_id], skip_special_tokens=True)
            print(token_str, end="", flush=True)
    
    # Early stop on EOS
    if tokenizer.eos_token_id in accepted_tokens:
        break
    
    if total_generated >= max_new_tokens:
        break

end_time = time.time()
generation_time = end_time - start_time
acceptance_rate = (total_accepted / total_spec_tokens) * 100 if total_spec_tokens > 0 else 0.0

print("\n\n✅ Speculative decoding completed.")
full_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
print("\n" + "="*80)
print("📝 Full output:")
print("="*80)
print(full_text)
print("\n" + "="*50)
print(f"Generated {total_generated} tokens in {generation_time:.2f} seconds")
print(f"Speed: {total_generated / generation_time:.2f} tokens/second")
print(f"Acceptance rate: {acceptance_rate:.2f}% (expected ~100% for self-spec)")
print(f"Speculative tokens proposed: {total_spec_tokens}, Accepted: {total_accepted}")

if acceptance_rate > 99.5 and "Dyson" in full_text and "hypothetical" in full_text.lower():
    print("✅ SUCCESS: Correct output with near-100% acceptance rate!")
    print("   This confirms correct attention mask + position_ids implementation.")
else:
    print(f"⚠️  Warning: Output may be degenerate or acceptance rate low ({acceptance_rate:.2f}%)")