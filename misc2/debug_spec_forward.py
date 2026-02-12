# debug_spec_forward_manual.py
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "deepseek-ai/DeepSeek-V2-Lite"
# model_name = "TechxGenus/DeepSeek-V2-Lite-AWQ"
# 設定記憶體限制
max_memory = {
    0: "22GB",
    1: "22GB",
    2: "22GB",
    3: "22GB"
}

# 載入 tokenizer 和 model
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    max_memory=max_memory,
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
model.eval()

prompt = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
<</SYS>>

What is a Dyson Sphere? [/INST]
"""

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
prompt_len = input_ids.shape[1]
max_new_tokens = 50
temperature = 0
top_p = 1.0

print(f"✅ Prompt length: {prompt_len}")
print("📝 Starting manual generation...\n")

start_time = time.time()

# === Step 1: First forward (full prompt) ===
position_ids = torch.arange(prompt_len, device=input_ids.device).unsqueeze(0)
attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=torch.float16, device=input_ids.device))
attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
    )

generated_ids = input_ids.clone()
past_key_values = outputs.past_key_values
total_len = prompt_len  # current total sequence length

# Sample first token
logits = outputs.logits[:, -1, :]
if temperature > 0:
    probs = F.softmax(logits / temperature, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
else:
    next_token = torch.argmax(logits, dim=-1, keepdim=True)

generated_ids = torch.cat([generated_ids, next_token], dim=1)
total_len += 1
token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
print(token_str, end="", flush=True)

# === Step 2: Incremental decoding ===
for step in range(1, max_new_tokens):
    new_token_id = generated_ids[:, -1:]  # [1, 1]
    new_position_id = torch.tensor([[total_len - 1]], device=input_ids.device)
    
    # ✅ Mask shape: [1, 1, 1, total_len]
    incremental_mask = torch.zeros(1, total_len, dtype=torch.float16, device=input_ids.device)
    incremental_mask[:, :total_len] = 1.0  # attend to all previous tokens
    attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 1, total_len]

    with torch.no_grad():
        outputs = model(
            input_ids=new_token_id,
            attention_mask=attention_mask,
            position_ids=new_position_id,
            past_key_values=past_key_values,
            use_cache=True,
        )
    
    logits = outputs.logits[:, -1, :]
    if torch.isnan(logits).any():
        print("\n💥 NaN detected!")
        break

    # Sampling
    if temperature > 0:
        probs = F.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
    else:
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    past_key_values = outputs.past_key_values
    total_len += 1

    token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
    print(token_str, end="", flush=True)

    if next_token.item() == tokenizer.eos_token_id:
        break

end_time = time.time()

# ✅ 修正：用 total_len - prompt_len 計算實際生成的 token 數量
num_generated_tokens = total_len - prompt_len

generation_time = end_time - start_time
tokens_per_second = num_generated_tokens / generation_time if generation_time > 0 else 0

print("\n\n✅ Done.")
full_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
print("\n" + "="*80)
print("📝 Full output:")
print("="*80)
print(full_text)
print("\n" + "="*50)
print(f"Generated {num_generated_tokens} tokens in {generation_time:.2f} seconds")
print(f"Speed: {tokens_per_second:.2f} tokens/second")