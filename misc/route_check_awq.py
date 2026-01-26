# from transformers import activations
# activations.PytorchGELUTanh = activations.GELUTanh


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "TechxGenus/DeepSeek-V2-Lite-AWQ"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")

layer_idx = 1  # 选一个 MoE 层
gate = model.model.layers[layer_idx].mlp.gate
records = {}

def gate_hook(module, inp, out):
    # out 是 (topk_indices, topk_weights)
    topk_indices, topk_weights, _ = out
    records["topk_idx"] = topk_indices.detach().cpu()
    records["topk_vals"] = topk_weights.detach().cpu()

hook = gate.register_forward_hook(gate_hook)

text = "Test routing for this token sequence."
inputs = tokenizer(text, return_tensors="pt")
inputs = {k: v.to(model.device) for k, v in inputs.items()}

with torch.no_grad():
    _ = model(**inputs)

hook.remove()

print("Top-k expert indices shape:", records["topk_idx"].shape)
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
for t, (ids, ps) in enumerate(zip(records["topk_idx"], records["topk_vals"])):
    print(f"token {t} ({tokens[t]}):")
    print("  experts:", ids.tolist())
    print("  probs:  ", [round(float(p), 4) for p in ps])