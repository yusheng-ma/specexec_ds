import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # add repo root to path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from copy import deepcopy

# --- Import your offloading components ---
from offloading.offload_engine import OffoadingCache
from offloading.storage_wrapper import ModuleWithStorage


# ======================
# Config
# ======================
model_name = "deepseek-ai/DeepSeek-V2-Lite"
main_device = torch.device("cuda:0")
target_layer_id = 1  # offload experts in this layer

# ======================
# Step 1: Load full model to extract real weights
# ======================
print("Loading full model to extract real weights...")
full_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu",
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
main_dtype = torch.float16
real_moe_layer = full_model.model.layers[target_layer_id].mlp

# ======================
# Step 2: Load main model with cpu init
# ======================
config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
num_layers = config.num_hidden_layers

device_map = {
    "model.embed_tokens": str(main_device),
    "model.norm": str(main_device),
    "lm_head": str(main_device),
}
for i in range(num_layers):
    device_map[f"model.layers.{i}"] = "cpu"

print("Loading model with cpu initialization...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map=device_map,
    low_cpu_mem_usage=True,
    torch_dtype=main_dtype,
    trust_remote_code=True,
)

# ======================
# Step 3: Prepare Expert Cache
# ======================
def make_device_module():
    module = deepcopy(real_moe_layer.experts[0])
    return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

cache = OffoadingCache(make_device_module, device_size=4)

num_experts = len(real_moe_layer.experts)
for eid in range(num_experts):
    expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
    uid = (target_layer_id, eid)
    cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

# ======================
# Step 4: Define Offload Wrapper
# ======================
class MoELayerWithOffload(nn.Module):
    def __init__(self, real_moe_layer, layer_id, expert_cache, device, dtype):
        super().__init__()
        self.config = real_moe_layer.config
        self.num_experts_per_tok = real_moe_layer.num_experts_per_tok
        self.layer_id = layer_id
        self.expert_cache = expert_cache
        self.num_experts = len(real_moe_layer.experts)

        # Clone and move gate to GPU
        self.gate = deepcopy(real_moe_layer.gate).to(device, dtype)
        assert next(self.gate.parameters()).device == device, "Gate not on correct device!"

        if hasattr(real_moe_layer, 'shared_experts') and real_moe_layer.shared_experts is not None:
            self.shared_experts = deepcopy(real_moe_layer.shared_experts).to(device, dtype)
        else:
            self.shared_experts = None

    def forward(self, hidden_states, *args, **kwargs):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        if self.training:
            raise NotImplementedError("Inference only.")

        return self.moe_infer_offloaded(hidden_states, topk_idx, topk_weight, orig_shape, identity)

    @torch.no_grad()
    def moe_infer_offloaded(self, x, topk_ids, topk_weight, orig_shape, identity):
        # Ensure tensors are on real device (defensive)
        x = x.to(x.device)
        topk_ids = topk_ids.to(x.device)
        topk_weight = topk_weight.to(x.device)

        # ✅ SAFE: Avoid torch.unique to bypass meta tensor issue
        unique_eids = sorted(set(topk_ids.cpu().flatten().tolist()))
        if not unique_eids:
            return torch.zeros_like(x).view(*orig_shape)

        loaded_experts = {}
        uids_to_load = [(self.layer_id, eid) for eid in unique_eids]
        for uid, module in self.expert_cache.load_modules(*uids_to_load):
            _, eid = uid
            loaded_experts[eid] = module

        cnts = topk_ids.new_zeros((topk_ids.shape[0], self.num_experts))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]

        outputs = []
        start_idx = 0
        for eid, num_tokens in enumerate(tokens_per_expert.cpu().tolist()):
            end_idx = start_idx + num_tokens
            if num_tokens == 0 or eid not in loaded_experts:
                continue
            expert_out = loaded_experts[eid](sorted_tokens[start_idx:end_idx])
            outputs.append(expert_out)
            start_idx = end_idx

        if outputs:
            outs = torch.cat(outputs, dim=0)
            new_x = torch.empty_like(outs)
            new_x[idxs] = outs
            final_out = (
                new_x.view(*topk_ids.shape, -1)
                .type(topk_weight.dtype)
                .mul_(topk_weight.unsqueeze(-1))
                .sum(dim=1)
                .type(new_x.dtype)
            )
        else:
            final_out = torch.zeros_like(x).view(*topk_ids.shape, -1).sum(dim=1)

        if self.shared_experts is not None:
            final_out = final_out + self.shared_experts(identity)

        return final_out.view(*orig_shape)


# ======================
# Step 5: Replace Target Layer & Set Eval Mode
# ======================
print(f"Replacing MoE layer {target_layer_id} with offload wrapper...")
model.model.layers[target_layer_id].mlp = MoELayerWithOffload(
    real_moe_layer=real_moe_layer,
    layer_id=target_layer_id,
    expert_cache=cache,
    device=main_device,
    dtype=main_dtype
).to(main_device)

model.eval()  # Critical for inference mode
print("✅ Replacement done.")


# ======================
# Step 6: Manual Generation
# ======================
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

prompt = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

What is a Dyson Sphere? [/INST]
"""

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(main_device)
prompt_len = input_ids.shape[1]
max_new_tokens = 20

print(f"✅ Prompt length: {prompt_len}")
print("📝 Starting manual generation with expert offload...\n")

# === First forward ===
position_ids = torch.arange(prompt_len, device=main_device).unsqueeze(0)
attention_mask = torch.tril(torch.ones(prompt_len, prompt_len, dtype=main_dtype, device=main_device))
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
total_len = prompt_len

next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
generated_ids = torch.cat([generated_ids, next_token], dim=1)
total_len += 1
print(tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

# === Incremental decoding ===
for step in range(1, max_new_tokens):
    new_token_id = generated_ids[:, -1:]
    new_position_id = torch.tensor([[total_len - 1]], device=main_device)
    incremental_mask = torch.ones(1, total_len, dtype=main_dtype, device=main_device)
    attention_mask = incremental_mask.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        outputs = model(
            input_ids=new_token_id,
            attention_mask=attention_mask,
            position_ids=new_position_id,
            past_key_values=past_key_values,
            use_cache=True,
        )

    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    generated_ids = torch.cat([generated_ids, next_token], dim=1)
    past_key_values = outputs.past_key_values
    total_len += 1

    token_str = tokenizer.decode([next_token.item()], skip_special_tokens=True)
    print(token_str, end="", flush=True)

    if next_token.item() == tokenizer.eos_token_id:
        break

print("\n\n✅ Done.")