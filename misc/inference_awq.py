import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "TechxGenus/DeepSeek-V2-Lite-AWQ"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.bfloat16, 
    device_map="auto",
    trust_remote_code=True  # DeepSeek 模型可能需要此参数
)

# ===== 第一步：生成回复（temperature=1.0, top_p=1.0）=====
text = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
<</SYS>>

What is a Dyson Sphere? [/INST]
"""

inputs = tokenizer(text, return_tensors="pt").to(model.device)

# 生成参数：temperature=1.0, top_p=1.0
generation_kwargs = {
    "max_new_tokens": 300,
    "temperature": 1.0,
    "top_p": 1.0,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
}

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        **generation_kwargs
    )

# 解码生成的文本（跳过输入部分）
response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("=" * 80)
print("🤖 模型回复 (temperature=1.0, top_p=1.0):")
print("=" * 80)
print(response.strip())
print("=" * 80)

# ===== 第二步：可选 - 分析 MoE 专家路由（针对完整序列）=====
layer_idx = 1  # 选择一个 MoE 层（根据模型结构调整）
try:
    gate = model.model.layers[layer_idx].mlp.gate
    records = {}

    def gate_hook(module, inp, out):
        topk_indices, topk_weights, _ = out
        records["topk_idx"] = topk_indices.detach().cpu()
        records["topk_vals"] = topk_weights.detach().cpu()

    hook = gate.register_forward_hook(gate_hook)

    # 对完整序列（输入+生成）进行一次前向传播以捕获专家选择
    full_input_ids = outputs[:, :outputs.shape[1]]  # 包含生成的token
    with torch.no_grad():
        _ = model(input_ids=full_input_ids)

    hook.remove()

    # 显示最后几个 token 的专家选择（聚焦生成部分）
    tokens = tokenizer.convert_ids_to_tokens(full_input_ids[0])
    start_idx = max(0, len(tokens) - 10)  # 只显示最后10个token
    print("\n🔍 MoE 专家路由分析（最后10个token，layer_idx={}）:".format(layer_idx))
    print("-" * 80)
    for t in range(start_idx, len(tokens)):
        token_str = tokens[t].replace('▁', ' ')  # 处理 SentencePiece 空格
        ids = records["topk_idx"][t].tolist()
        probs = [round(float(p), 4) for p in records["topk_vals"][t]]
        print(f"Token {t:3d} ('{token_str:10s}'): experts={ids}, probs={probs}")
    print("-" * 80)

except AttributeError as e:
    print(f"\n⚠️  专家路由分析跳过: 模型结构可能不包含标准 MoE gate 层 ({e})")