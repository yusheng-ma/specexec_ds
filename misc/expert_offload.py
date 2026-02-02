#!/usr/bin/env python3
"""
Multi-layer Expert Offloading for DeepSeek-V2-Lite (fixed MoE layers: 1~26).
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional

# --- Import your offloading components ---
from offloading.storage_wrapper import ModuleWithStorage

# ======================
# Helper: deepcopy without device issue
# ======================

def deepcopy_module(module: nn.Module) -> nn.Module:
    original_device = next(module.parameters()).device
    cpu_copy = deepcopy(module.to("cpu"))
    return cpu_copy.to(original_device)

# ======================
# Expert Offloading Cache (Shared Across Layers)
# ======================

ModuleUID = Any

class ExpertOffloadingCache(nn.Module):
    def __init__(
        self,
        make_device_module: Callable[[], ModuleWithStorage],
        device_buffer_size: int,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        assert device_buffer_size > 0
        self.module_type = self.module_size = self.device = None
        self._active = False

        first_module = self._check_module(make_device_module())
        if device is None:
            device = self.device
        self.device = device

        self.device_buffers: List[ModuleWithStorage] = [first_module]
        self.buffer_streams: List[torch.cuda.Stream] = [torch.cuda.Stream(device=device)]
        for _ in range(device_buffer_size - 1):
            mod = self._check_module(make_device_module())
            self.device_buffers.append(mod)
            self.buffer_streams.append(torch.cuda.Stream(device=device))

        self.buffer_uids: List[Optional[ModuleUID]] = [None] * device_buffer_size
        self.offloaded_storages: Dict[ModuleUID, torch.UntypedStorage] = {}

    def _check_module(self, module: ModuleWithStorage) -> ModuleWithStorage:
        assert isinstance(module.storage, torch.UntypedStorage)
        if self.module_type is None:
            self.module_type = type(module)
            self.module_size = len(module.storage)
            self.device = module.storage.device
        else:
            assert isinstance(module, self.module_type)
            assert len(module.storage) == self.module_size
            assert module.storage.device == self.device
        return module

    def add_module(self, uid: ModuleUID, module: ModuleWithStorage):
        assert uid is not None
        assert uid not in self.offloaded_storages
        self.add_module_by_storage(uid, module.storage)

    def add_module_by_storage(self, uid: ModuleUID, storage: torch.UntypedStorage):
        assert uid is not None
        assert uid not in self.offloaded_storages
        assert isinstance(storage, torch.UntypedStorage)
        assert len(storage) == self.module_size
        self.offloaded_storages[uid] = storage.cpu().pin_memory(self.device)

    def get_experts(self, uids: List[ModuleUID]) -> Dict[ModuleUID, ModuleWithStorage]:
        if not uids:
            return {}

        assert not self._active, "Concurrent get_experts() calls are not allowed"
        self._active = True

        try:
            seen = set()
            unique_uids = []
            for uid in uids:
                if uid not in seen:
                    unique_uids.append(uid)
                    seen.add(uid)

            uid_to_buffer_idx = {
                uid: i for i, uid in enumerate(self.buffer_uids) if uid is not None
            }
            missing_uids = [uid for uid in unique_uids if uid not in uid_to_buffer_idx]

            num_free = sum(1 for uid in self.buffer_uids if uid is None)
            num_needed = len(missing_uids)
            if num_needed > num_free:
                num_evict = num_needed - num_free
                evicted_count = 0
                for i in range(len(self.buffer_uids)):
                    if self.buffer_uids[i] is not None and evicted_count < num_evict:
                        self.buffer_uids[i] = None
                        evicted_count += 1
                    if evicted_count >= num_evict:
                        break

            free_indices = [i for i, uid in enumerate(self.buffer_uids) if uid is None]
            if len(free_indices) < len(missing_uids):
                raise RuntimeError(
                    f"Cannot load {len(missing_uids)} experts with only {len(self.device_buffers)} buffers. "
                    f"Consider increasing device_buffer_size."
                )

            for i, uid in enumerate(missing_uids):
                buf_idx = free_indices[i]
                stream = self.buffer_streams[buf_idx]
                with torch.cuda.stream(stream):
                    self.device_buffers[buf_idx].storage.copy_(
                        self.offloaded_storages[uid], non_blocking=True
                    )
                self.buffer_uids[buf_idx] = uid

            result = {}
            for buf_idx, uid in enumerate(self.buffer_uids):
                if uid is not None and uid in seen:
                    torch.cuda.default_stream(self.device).wait_stream(self.buffer_streams[buf_idx])
                    result[uid] = self.device_buffers[buf_idx]

            return result

        finally:
            self._active = False

# ======================
# MoE Layer Wrapper (Supports Any Layer ID)
# ======================

class MoELayerWithOffload(nn.Module):
    def __init__(
        self,
        real_moe_layer: nn.Module,
        layer_id: int,
        expert_cache: ExpertOffloadingCache,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.num_experts_per_tok = getattr(real_moe_layer, "num_experts_per_tok", 2)
        self.layer_id = layer_id
        self.expert_cache = expert_cache
        self.num_experts = len(real_moe_layer.experts)

        self.gate = deepcopy_module(real_moe_layer.gate).to(device=device, dtype=dtype)
        assert next(self.gate.parameters()).device == device

        if hasattr(real_moe_layer, "shared_experts") and real_moe_layer.shared_experts is not None:
            self.shared_experts = deepcopy_module(real_moe_layer.shared_experts).to(device=device, dtype=dtype)
        else:
            self.shared_experts = None

    @torch.no_grad()
    def forward(self, hidden_states, *args, **kwargs):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        if self.training:
            raise NotImplementedError("Inference only.")

        unique_eids = torch.unique(topk_idx).cpu().tolist()
        if not unique_eids:
            return torch.zeros_like(hidden_states).view(*orig_shape)

        uids = [(self.layer_id, eid) for eid in unique_eids]
        loaded_experts = self.expert_cache.get_experts(uids)

        cnts = topk_idx.new_zeros((topk_idx.shape[0], self.num_experts))
        cnts.scatter_(1, topk_idx, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_idx.view(-1).argsort()
        sorted_tokens = hidden_states[idxs // topk_idx.shape[1]]

        outputs = []
        start_idx = 0
        for eid, num_tokens in enumerate(tokens_per_expert.cpu().tolist()):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert_module = loaded_experts.get((self.layer_id, eid))
            if expert_module is None:
                continue
            expert_out = expert_module(sorted_tokens[start_idx:end_idx])
            outputs.append(expert_out)
            start_idx = end_idx

        if outputs:
            outs = torch.cat(outputs, dim=0)
            new_x = torch.empty_like(outs)
            new_x[idxs] = outs
            final_out = (
                new_x.view(*topk_idx.shape, -1)
                .type(topk_weight.dtype)
                .mul_(topk_weight.unsqueeze(-1))
                .sum(dim=1)
                .type(new_x.dtype)
            )
        else:
            final_out = torch.zeros_like(hidden_states).view(*topk_idx.shape, -1).sum(dim=1)

        if self.shared_experts is not None:
            final_out = final_out + self.shared_experts(identity)

        return final_out.view(*orig_shape)

# ======================
# Main Script
# ======================

def main():
    model_name = "deepseek-ai/DeepSeek-V2-Lite"
    main_device = torch.device("cuda:0")
    main_dtype = torch.float16

    print("Loading full model to extract real weights...")
    full_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers  # should be 50

    # === Hard-coded MoE layers for DeepSeek-V2-Lite ===
    moe_layer_ids = list(range(1, 27))  # layers 1 to 26 inclusive
    print(f"Using hard-coded MoE layers: {moe_layer_ids} (total: {len(moe_layer_ids)})")

    # === Load main model with CPU init ===
    device_map = {
        "model.embed_tokens": str(main_device),
        "model.norm": str(main_device),
        "lm_head": str(main_device),
    }
    for i in range(num_layers):
        device_map[f"model.layers.{i}"] = "cpu"

    print("Loading model with CPU initialization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    # === Prepare shared expert cache ===
    sample_moe_layer = full_model.model.layers[moe_layer_ids[0]].mlp
    num_experts = len(sample_moe_layer.experts)
    num_experts_per_tok = getattr(sample_moe_layer, 'num_experts_per_tok', 2)

    def make_device_module():
        module = deepcopy(sample_moe_layer.experts[0])
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    # Estimate buffer size: assume worst-case unique experts across all MoE layers
    estimated_unique_per_forward = len(moe_layer_ids) * num_experts_per_tok * 2
    device_buffer_size = max(64, min(num_experts, estimated_unique_per_forward))
    print(f"Using device_buffer_size = {device_buffer_size}")

    cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=device_buffer_size,
        device=main_device,
    )

    # Register all experts from all MoE layers
    for layer_id in moe_layer_ids:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
            uid = (layer_id, eid)
            cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

    # Replace all MoE layers
    for layer_id in moe_layer_ids:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        model.model.layers[layer_id].mlp = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=cache,
            device=main_device,
            dtype=main_dtype,
        ).to(main_device)
        print(f"Replaced MoE layer {layer_id}")

    model.eval()
    print("✅ All MoE layers (1-26) replaced with offload wrappers.")

    # === Generation ===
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
    print("📝 Starting generation with multi-layer expert offload...\n")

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


if __name__ == "__main__":
    main()