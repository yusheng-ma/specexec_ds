"""Engine for speculative offloading; based on original work by dvmazur@ and lavawolfiee@"""
import sys
from collections import deque, OrderedDict
# from itertools import chain
from typing import Any, Callable, Deque, Dict, Iterator, Optional, Tuple, List

import torch
import torch.nn as nn

from copy import deepcopy

from offloading.storage_wrapper import ModuleWithStorage

from specdec import utils
if "logger" not in globals():
    logger = utils.get_logger()

ModuleUID = Any


class OffoadingCache(torch.nn.Module):
    def __init__(self, make_device_module: Callable[[], ModuleWithStorage], device_size: int):
        """
        A memory manager that dynamically loads an array of modules with identical hyperparameters
        :param make_device_module: a function that creates a new module instance on the main device (e.g. cuda)
          - each call to make_module must return a new instance of module; cannot reuse pre-existing ones
          - the device of the created module will dictate the device of this cache
        :param device_size: number of modules that can be loaded to CUDA simultaneously
        """
        super().__init__()
        assert device_size > 0
        self.module_type = self.module_size = self.device = None
        self.active = False
        self.all_device_buffers = torch.nn.ModuleList([self._check_module(make_device_module()) for _ in range(device_size)])
        self.loaded_device_module_buffers: Deque[Tuple[ModuleWithStorage, Optional[ModuleUID], torch.cuda.Stream]] = deque(
            [(module_buffer, None, torch.cuda.Stream()) for module_buffer in self.all_device_buffers]
        )
        self.offloaded_storages: Dict[ModuleUID, torch.UntypedStorage] = {}
        assert self.module_size is not None

    # def get_storage_offsets(self):
    #     offsets = {}
    #     edge_offset = 0

    #     for name, module in chain(self.all_device_buffers[0].named_parameters(), self.all_device_buffers[0].named_buffers()):
    #         assert isinstance(module, torch.Tensor)
    #         offsets[name] = (edge_offset, edge_offset + module.nbytes)
    #         edge_offset += module.nbytes

    #     return offsets, edge_offset

    def _check_module(self, module: ModuleWithStorage):
        assert isinstance(module.storage, torch.UntypedStorage)
        logger.debug(f"here check module and give device to {module.storage.device} (module.storage.device)")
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
        """Register a new module to the cache and associate it with uid"""
        assert self.module_type is not None
        assert isinstance(module, self.module_type)
        return self.add_module_by_storage(uid, module.storage)

    def add_module_by_storage(self, uid: ModuleUID, storage: torch.UntypedStorage):
        """Register a new module defined by its storage"""
        assert uid is not None, "uid cannot be None"
        assert uid not in self.offloaded_storages, f"Module UID {uid} already registered"
        assert isinstance(storage, torch.UntypedStorage)
        assert len(storage) == self.module_size
        self.offloaded_storages[uid] = storage.cpu().pin_memory(self.device)

    def load_modules(self, *uids_to_load: ModuleUID) -> Iterator[Tuple[ModuleUID, ModuleWithStorage]]:
        """
        Loads modules with the specified UIDs, returns an iterator over requested modules.
        :note: The loaded module is only valid for one iteration, i.e. before the next module is loaded.
        :param uids_to_load: iterate over the specified module uids. Same uids as in add_module
        :returns: an iterator that yields (layer_uid, module) pairs, only usable inside the for loop
        :example:
        >>> for layer_index, layer in module_cache.load_modules(range(num_layers)):
        >>>     hidden_states, = layer(hidden_states)
        """
        assert len(set(uids_to_load)) == len(uids_to_load)
        assert not self.active, "already loading experts; buffers are busy"

        try:
            self.active = True
            index_of_next_uid_to_load = 0  # index of the next info that is supposed to be loaded
            for _ in range(len(self.loaded_device_module_buffers)):
                loaded_module_buffer, loaded_uid, load_stream = self.loaded_device_module_buffers.popleft()
                next_uid_to_load = uids_to_load[index_of_next_uid_to_load]
                if loaded_uid != next_uid_to_load:
                    with torch.cuda.stream(load_stream):
                        loaded_module_buffer.storage.copy_(self.offloaded_storages[next_uid_to_load], non_blocking=True)
                self.loaded_device_module_buffers.append((loaded_module_buffer, next_uid_to_load, load_stream))
                index_of_next_uid_to_load += 1

            for uid_to_yield in uids_to_load:
                loaded_module_buffer, loaded_uid, load_stream = self.loaded_device_module_buffers.popleft()
                assert loaded_uid == uid_to_yield
                torch.cuda.default_stream(self.device).wait_stream(load_stream)
                yield uid_to_yield, loaded_module_buffer

                next_uid_to_load = uids_to_load[index_of_next_uid_to_load % len(uids_to_load)]
                #  ^-- note: when index_of_next_uid_to_load >= len(uids_to_load), this will pre-load first few layers
                load_stream.wait_stream(torch.cuda.default_stream(self.device))
                with torch.cuda.stream(load_stream):
                    loaded_module_buffer.storage.copy_(self.offloaded_storages[next_uid_to_load], non_blocking=True)
                self.loaded_device_module_buffers.append((loaded_module_buffer, next_uid_to_load, load_stream))
                index_of_next_uid_to_load += 1
        except Exception as e:
            print(e)
            pass
        finally:
            if len(self.loaded_device_module_buffers) != len(self.all_device_buffers):  # error handling
                print(f"Recovering {len(self.all_device_buffers) - len(self.loaded_device_module_buffers)} buffers", file=sys.stderr)
                self.loaded_device_module_buffers: Deque[Tuple[ModuleWithStorage, Optional[ModuleUID]]] = deque(
                    [(module_buffer, None, torch.cuda.Stream()) for module_buffer in self.all_device_buffers]
                )
            self.active = False


# Deepseek expert offload relative code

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
        self.lru_order = OrderedDict()  # uid -> access order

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

        # Debug: check weight norm (using a sample expert if available)
        if logger.isEnabledFor(10) and not hasattr(self, '_sample_norm'):
            try:
                # Try to create a temporary tensor from storage
                # Method 1: Use torch.ByteTensor and view as float16
                byte_tensor = torch.ByteTensor(storage)
                if byte_tensor.numel() % 2 == 0:  # float16 is 2 bytes
                    temp_tensor = byte_tensor.view(torch.float16)
                    self._sample_norm = torch.norm(temp_tensor).item()
                    logger.debug(f"Sample expert norm: {self._sample_norm:.2f}")
                else:
                    logger.debug("Cannot compute norm: storage size not divisible by 2")
            except Exception as e:
                logger.debug(f"Failed to compute expert norm: {e}")
    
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

            # Build current mapping
            uid_to_buffer_idx = {
                uid: i for i, uid in enumerate(self.buffer_uids) if uid is not None
            }
            missing_uids = [uid for uid in unique_uids if uid not in uid_to_buffer_idx]

            if not missing_uids:
                # All hits
                result = {}
                for buf_idx, uid in enumerate(self.buffer_uids):
                    if uid is not None and uid in seen:
                        torch.cuda.default_stream(self.device).wait_stream(self.buffer_streams[buf_idx])
                        result[uid] = self.device_buffers[buf_idx]
                # Update LRU
                for uid in uids:
                    if uid in self.lru_order:
                        self.lru_order.move_to_end(uid)
                return result

            num_free = sum(1 for uid in self.buffer_uids if uid is None)
            num_needed = len(missing_uids)

            # Evict LRU if needed
            if num_needed > num_free:
                num_evict = num_needed - num_free
                evicted_count = 0
                lru_items = list(self.lru_order.keys())
                for uid in lru_items:
                    if evicted_count >= num_evict:
                        break
                    # Find buffer index
                    buf_idx = None
                    for i, buf_uid in enumerate(self.buffer_uids):
                        if buf_uid == uid:
                            buf_idx = i
                            break
                    if buf_idx is not None:
                        self.buffer_uids[buf_idx] = None
                        self.lru_order.pop(uid)
                        evicted_count += 1

            free_indices = [i for i, uid in enumerate(self.buffer_uids) if uid is None]
            if len(free_indices) < len(missing_uids):
                raise RuntimeError(f"Not enough buffers after eviction: free={len(free_indices)}, need={len(missing_uids)}")

            # Load missing experts
            for i, uid in enumerate(missing_uids):
                buf_idx = free_indices[i]
                stream = self.buffer_streams[buf_idx]
                with torch.cuda.stream(stream):
                    self.device_buffers[buf_idx].storage.copy_(
                        self.offloaded_storages[uid], non_blocking=True
                    )
                self.buffer_uids[buf_idx] = uid

            # Wait and build result
            result = {}
            for buf_idx, uid in enumerate(self.buffer_uids):
                if uid is not None and uid in seen:
                    torch.cuda.default_stream(self.device).wait_stream(self.buffer_streams[buf_idx])
                    result[uid] = self.device_buffers[buf_idx]

            # Update LRU order
            for uid in uids:
                if uid in self.lru_order:
                    self.lru_order.move_to_end(uid)
                else:
                    self.lru_order[uid] = True

            return result

        finally:
            self._active = False

    def _evict_lru(self, num_to_evict: int):
        """Evict LRU experts to free up buffers."""
        evicted_count = 0
        lru_items = list(self.lru_order.keys())
        for uid in lru_items:
            if evicted_count >= num_to_evict:
                break
            # Find buffer index
            buf_idx = None
            for i, buf_uid in enumerate(self.buffer_uids):
                if buf_uid == uid:
                    buf_idx = i
                    break
            if buf_idx is not None:
                self.buffer_uids[buf_idx] = None
                self.lru_order.pop(uid)
                evicted_count += 1

    def prefetch_experts(self, uids: List[ModuleUID]):
        """Start async copy of experts to device buffers (non-blocking)."""
        if not uids:
            return

        # Remove duplicates while preserving order
        seen = set()
        unique_uids = []
        for uid in uids:
            if uid not in seen:
                unique_uids.append(uid)
                seen.add(uid)

        # Check which are already in buffer
        uid_to_buffer_idx = {
            uid: i for i, uid in enumerate(self.buffer_uids) if uid is not None
        }
        missing_uids = [uid for uid in unique_uids if uid not in uid_to_buffer_idx]

        if not missing_uids:
            # All already loaded
            for uid in uids:
                if uid in self.lru_order:
                    self.lru_order.move_to_end(uid)
            return

        num_free = sum(1 for uid in self.buffer_uids if uid is None)
        num_needed = len(missing_uids)

        # Evict LRU if needed
        if num_needed > num_free:
            self._evict_lru(num_needed - num_free)
            num_free = sum(1 for uid in self.buffer_uids if uid is None)

        free_indices = [i for i, uid in enumerate(self.buffer_uids) if uid is None]
        if len(free_indices) < len(missing_uids):
            raise RuntimeError(f"Not enough buffers after eviction: free={len(free_indices)}, need={len(missing_uids)}")

        # Start async copy
        for i, uid in enumerate(missing_uids):
            buf_idx = free_indices[i]
            stream = self.buffer_streams[buf_idx]
            with torch.cuda.stream(stream):
                self.device_buffers[buf_idx].storage.copy_(
                    self.offloaded_storages[uid], non_blocking=True
                )
            self.buffer_uids[buf_idx] = uid
            self.lru_order[uid] = True  # Mark as recently used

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
        real_gate: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.expert_cache = expert_cache
        self.num_experts = len(real_moe_layer.experts)
        self.num_experts_per_tok = getattr(real_moe_layer, "num_experts_per_tok", 2)

        if real_gate is not None:
            self.gate = deepcopy_module(real_gate).to(device=device, dtype=dtype)
        else:
            self.gate = deepcopy_module(real_moe_layer.gate).to(device=device, dtype=dtype)
        assert next(self.gate.parameters()).device == device

        if hasattr(real_moe_layer, "shared_experts") and real_moe_layer.shared_experts is not None:
            self.shared_experts = deepcopy_module(real_moe_layer.shared_experts).to(device=device, dtype=dtype)
        else:
            self.shared_experts = None

        # === DEBUG: Only initialize CERTAIN debug copy to avoid OOM ===
        if logger.isEnabledFor(10) and layer_id in [1, 2]:
            logger.debug(f"Initializing debug copy for layer {layer_id}")
            self._debug_full_moe = deepcopy(real_moe_layer).to(device=device, dtype=dtype)
            # else: skip debug copy for other layers

    @torch.no_grad()
    def forward(self, hidden_states, *args, **kwargs):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])  # (total_tokens, hidden_size)

        if self.training:
            raise NotImplementedError("Inference only.")

        assert topk_idx.dim() == 2, f"Expected 2D topk_idx, got {topk_idx.shape}"
        total_tokens, k = topk_idx.shape
        hidden_size = hidden_states.shape[-1]

        # Safety check
        assert topk_idx.min() >= 0, f"topk_idx contains negative indices: {topk_idx.min().item()}"
        assert topk_idx.max() < self.num_experts, (
            f"topk_idx out of bounds: max={topk_idx.max().item()}, num_experts={self.num_experts}"
        )

        unique_eids = sorted(set(topk_idx.cpu().flatten().tolist()))
        if not unique_eids:
            return torch.zeros_like(identity)

        uids = [(self.layer_id, eid) for eid in unique_eids]
        loaded_experts = self.expert_cache.get_experts(uids)

        # Verify all requested experts are loaded
        for uid in uids:
            if uid not in loaded_experts:
                raise RuntimeError(f"Requested expert {uid} not loaded by cache!")

        # === OPTIMIZED: Count tokens per expert and move to CPU once ===
        cnts = topk_idx.new_zeros((total_tokens, self.num_experts))
        cnts.scatter_(1, topk_idx, 1)
        tokens_per_expert_cpu = cnts.sum(dim=0).cpu().tolist()  # ✅ Critical: avoid .item() in loop

        # Sort tokens by expert assignment
        flat_topk_idx = topk_idx.view(-1)  # (total_tokens * k,)
        idxs = flat_topk_idx.argsort()      # (total_tokens * k,)
        sorted_tokens = hidden_states[idxs // k]  # (total_tokens * k, hidden_size)

        # Dispatch to experts — ONLY non-zero ones
        outputs = []
        start_idx = 0
        for eid in range(self.num_experts):
            num_tokens = tokens_per_expert_cpu[eid]  # ✅ Pure Python int, no sync
            if num_tokens == 0:
                continue
            end_idx = start_idx + num_tokens
            uid = (self.layer_id, eid)
            expert_module = loaded_experts[uid]
            expert_input = sorted_tokens[start_idx:end_idx]
            expert_output = expert_module(expert_input)
            outputs.append(expert_output)
            start_idx = end_idx

        # Reconstruct output
        outs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0, hidden_size)
        assert outs.shape[0] == total_tokens * k, f"outs length {outs.shape[0]} != {total_tokens * k}"

        new_x = torch.empty(total_tokens * k, hidden_size, dtype=outs.dtype, device=outs.device)
        new_x[idxs] = outs

        final_out = (
            new_x.view(total_tokens, k, hidden_size)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )

        if self.shared_experts is not None:
            final_out = final_out + self.shared_experts(identity)

        # Debug: Compare with ground truth
        if logger.isEnabledFor(10) and hasattr(self, '_debug_full_moe'):
            # Check one expert weight norm
            orig_expert = self._debug_full_moe.experts[0]
            loaded_expert = loaded_experts.get((self.layer_id, 0))
            if loaded_expert is not None:
                orig_norm = torch.norm(list(orig_expert.parameters())[0]).item()
                loaded_norm = torch.norm(list(loaded_expert.module.parameters())[0]).item()
                logger.debug(f"Layer {self.layer_id} Expert 0 weight norm: orig={orig_norm:.4f}, loaded={loaded_norm:.4f}")

            with torch.no_grad():
                gt_out = self._debug_full_moe(hidden_states.view(*orig_shape))
            diff = torch.abs(final_out - gt_out).max().item()
            mean_diff = torch.abs(final_out - gt_out).mean().item()
            logger.debug(f"Layer {self.layer_id} | Max diff: {diff:.2e}, Mean diff: {mean_diff:.2e}")
            if diff > 1e-3:
                logger.warning(f"Large numerical difference in layer {self.layer_id}! Max diff: {diff:.2e}")

        return final_out.view(*orig_shape)