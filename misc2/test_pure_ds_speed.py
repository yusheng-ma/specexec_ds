from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time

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

# 使用你提供的 prompt（注意：非官方推薦格式，但可運行）
PROMPT = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
<</SYS>>

What is a Dyson Sphere? [/INST]
"""

# Tokenize 輸入
inputs = tokenizer(PROMPT, return_tensors="pt").to(model.device)
input_length = inputs.input_ids.shape[1]

# 開始計時並生成
start_time = time.time()
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        temperature=0,
        top_p=1,
        pad_token_id=tokenizer.eos_token_id
    )
end_time = time.time()

# 解碼生成內容（跳過 prompt 部分）
generated_tokens = outputs[0][input_length:]
response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

# 計算速度
generation_time = end_time - start_time
num_generated_tokens = generated_tokens.shape[0]
tokens_per_second = num_generated_tokens / generation_time if generation_time > 0 else 0

# 輸出結果
print("Response:\n", response)
print("\n" + "="*50)
print(f"Generated {num_generated_tokens} tokens in {generation_time:.2f} seconds")
print(f"Speed: {tokens_per_second:.2f} tokens/second")