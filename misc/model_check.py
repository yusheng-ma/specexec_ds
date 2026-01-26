import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

model_name = "deepseek-ai/DeepSeek-V2-Lite"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = "left"
tokenizer.pad_token_id = tokenizer.eos_token_id

# Model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Generation config
gen_config = GenerationConfig.from_pretrained(model_name)
gen_config.pad_token_id = gen_config.eos_token_id
model.generation_config = gen_config

# 打印所有 modules（名称 + 类型）
for name, module in model.named_modules():
    print(name, "->", module.__class__.__name__)

text = "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is"
inputs = tokenizer(text, return_tensors="pt")

# 只需把 inputs 移到 model.device
inputs = {k: v.to(model.device) for k, v in inputs.items()}

outputs = model.generate(**inputs, max_new_tokens=40)
result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(result)