import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # add repo root to path

import torch
from transformers import AutoModelForCausalLM, AutoConfig
from copy import deepcopy

from offloading.offload_engine import OffoadingCache
from offloading.storage_wrapper import ModuleWithStorage

# ============

model_name = "deepseek-ai/DeepSeek-V2-Lite"
main_device = torch.device("cuda:0")
layer_on_device = list(range(0, 2))

config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
num_layers = config.num_hidden_layers

device_map = {
    "model.embed_tokens": str(main_device),
    "model.norm": str(main_device),
    "lm_head": str(main_device),
}
for i in range(num_layers):
    if i in layer_on_device:
        device_map[f"model.layers.{i}"] = str(main_device)
    else:
        device_map[f"model.layers.{i}"] = "meta"

# --- Step 2: Load model with precise device placement ---
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map=device_map,
    low_cpu_mem_usage=True,
    torch_dtype="auto",
    trust_remote_code=True,
)

main_dtype = next(model.parameters()).dtype
# ==========

def make_device_module(): # expertly
    module = deepcopy(model.model.layers[1].mlp.experts[0])
    return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

cache = OffoadingCache(make_device_module, device_size=2) # keep 2 experts?

expert_idx = 0
module = ModuleWithStorage(deepcopy(model.model.layers[1].mlp.experts[expert_idx]).to(dtype=main_dtype))
cache.add_module(uid=expert_idx, module=module)

expert_idx = 1
module = ModuleWithStorage(deepcopy(model.model.layers[1].mlp.experts[expert_idx]).to(dtype=main_dtype))
cache.add_module(uid=expert_idx, module=module)


# ========
# Get device and dtype from parameters
param = next(model.parameters())
B, L = 2, 8
hidden_size = model.config.hidden_size
x = torch.randn(B, L, hidden_size, dtype=param.dtype, device=param.device)


with torch.no_grad(): # 幹所以這邊變成sequential 去處理experts...?
    # process 0 and 1
    y_ref = x
    expert = deepcopy(model.model.layers[1].mlp.experts[0]).to(dtype=main_dtype, device=main_device)
    y_ref = expert(y_ref)
    expert = deepcopy(model.model.layers[1].mlp.experts[1]).to(dtype=main_dtype, device=main_device)
    y_ref = expert(y_ref)

    y = x
    for expert_idx, module in cache.load_modules(*[0, 1]):
        y = module(y)

    assert torch.allclose(y, y_ref)

print("yeah above shows 幹所以這邊變成sequential 去處理experts")
# ========
expert1 = ModuleWithStorage(model.model.layers[1].mlp.experts[0])
expert2 = ModuleWithStorage(model.model.layers[1].mlp.experts[1])

# print("Expert1:", expert1)
# print("Expert2:", expert2)

# Get device and dtype from parameters
param = next(expert1.parameters())
B, L = 2, 8
hidden_size = model.config.hidden_size
x = torch.randn(B, L, hidden_size, dtype=param.dtype, device=param.device)

# Forward
with torch.no_grad():
    out1 = expert1(x)
    out2 = expert2(x)

assert not torch.all(out1 == out2)

expert1.storage.copy_(expert2.storage)

with torch.no_grad():
    out1_new = expert1(x)
    out2_new = expert2(x)

assert not torch.all(out1_new == out1)
assert torch.all(out1_new == out2_new)
assert torch.all(out2_new == out2)

print(f"Input shape:   {x.shape}")
print(f"Output1 shape: {out1.shape}")
print(f"Output2 shape: {out2.shape}")
print("✅ Expert forward succeeded!")

import inspect

# Get the original expert (not wrapped)
original_expert = model.model.layers[1].mlp.experts[0]

print("Expert type:", type(original_expert))
try:
    file_path = inspect.getfile(original_expert.__class__)
    print("Defined in:", file_path)
except TypeError:
    print("Could not determine source file (possibly built-in or dynamic).")