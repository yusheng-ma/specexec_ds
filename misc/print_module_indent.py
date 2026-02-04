from transformers import AutoModelForCausalLM
import torch

model_name = "deepseek-ai/DeepSeek-V2-Lite"

# Instantiates architecture without allocating real memory
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="meta",  # Critical: uses meta device (no actual weights loaded)
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

print(model)
# Now you can inspect components
# for name, module in model.named_modules():
#     print(name)