from copy import deepcopy

import copy

import accelerate
import optimum
import safetensors
import torch
import transformers
from auto_gptq.modeling._utils import autogptq_post_init
from auto_gptq.utils.exllama_utils import exllama_set_max_input_length
from optimum.gptq import GPTQQuantizer
from optimum.gptq.quantizer import ExllamaVersion
from optimum.gptq.utils import get_device
from tqdm.auto import trange
from typing import Optional

# from transformers.modeling_utils import _add_variant, cached_file, SAFE_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME, get_checkpoint_shard_files  # noqa: F401
from transformers.modeling_utils import _load_state_dict_into_meta_model
from transformers.utils.quantization_config import GPTQConfig

from offloading.model_loader import Loader
from offloading.offload_engine import OffoadingCache, ExpertOffloadingCache, MoELayerWithOffload
from offloading.storage_wrapper import ModuleWithStorage

from specdec import utils

if "logger" not in globals():
    logger = utils.get_logger()


def load_offloaded_model(model_name, device_size=3, main_device=torch.device("cuda"), main_dtype=torch.float16):

    device_map = {
        "model.embed_tokens": "cuda:0",
        "model.layers": "meta",
        "model.norm": "cuda:0",
        "lm_head": "cuda:0",
        "model.rotary_emb": "cuda:0",
    }

    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map=device_map, low_cpu_mem_usage=True, torch_dtype=torch.float16, trust_remote_code=True)

    # load config
    model_config = transformers.AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    # model_config = transformers.LlamaModel._autoset_attn_implementation(model_config)  # fix config._attn_implementation  # IS IT NEEDED W/O GPTQ ?
    # should be 'sdpa' if enabled / available, see model._check_and_enable_sdpa(...) also transformers.utils.is_torch_sdpa_available()

    loader = Loader(model_name)

    def make_module():
        with torch.device(main_device):
            original_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float16)
            module = type(model.model.layers[0])(model_config, layer_idx=0)
            torch.set_default_dtype(original_dtype)

        # module = deepcopy(sample_layer)
        module.layer_idx = None
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    with utils.Timing(synchronize=True) as t:
        cache = OffoadingCache(make_module, device_size=device_size)  # <-- keep :device_size: modules on device
    logger.debug(f"OffoadingCache created in {t.elapsed:.6f}")

    # offsets, storage_size_bytes = cache.get_storage_offsets()
    offsets = cache.all_device_buffers[0].offsets
    logger.debug("offsets, storage_size_bytes", offsets)

    for layer_idx in trange(model.config.num_hidden_layers, desc="Filling CPU modules storage"):
        logger.debug(f"start loading layer {layer_idx} {'.' * 48}")
        with accelerate.init_empty_weights():
            layer_ = type(model.model.layers[0])(model_config, layer_idx)
        logger.debug(f"created empty layer {layer_idx}")

        loader.fill_layer(layer_, layer_idx)
        logger.debug(f"filled layer {layer_idx}")

        module = ModuleWithStorage(layer_.to(dtype=main_dtype), offsets=offsets)
        logger.debug(f"MWS layer {layer_idx}")

        cache.add_module(uid=layer_idx, module=module)
        logger.debug(f"added layer {layer_idx}")

        del layer_
        logger.debug(f"done with layer {layer_idx}")

    model.model.layers = OffloadedLayerIter(cache)

    return model


class OffloadedLayerIter(torch.nn.Module):
    def __init__(self, cache):
        super().__init__()
        self.cache = cache  # this module owns cache

    def __iter__(self):
        for layer_idx, module in self.cache.load_modules(*range(len(self.cache.offloaded_storages))):
            module.module.self_attn.layer_idx = layer_idx
            yield module

    def __getitem__(self, idx):
        return self.cache.all_device_buffers[idx]


def load_transformer_layer_gptq(
    layer_idx: int, model_file_path, model_config, quantizer, device: torch.device
) -> transformers.models.llama.modeling_llama.LlamaDecoderLayer:
    """
    Loads a single Llama layer from a model checkpoint in GPTQ format
    returns layer, that still requires post_init() call
    """

    layer_prefix = f"model.layers.{layer_idx}."

    # Load tensors whose keys start with the layer_prefix
    loaded_layer_state_dict = {}
    with safetensors.safe_open(model_file_path, framework="pt", device=device) as f:
        for key in f.keys():
            if key.startswith(layer_prefix):
                loaded_layer_state_dict[key] = f.get_tensor(key)

    # get empty Llama layer
    with torch.device(device):
        original_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)

        if model_config.model_type == "llama":
            layer_class = transformers.models.llama.modeling_llama.LlamaDecoderLayer
        elif model_config.model_type == "mixtral":
            layer_class = transformers.models.mixtral.modeling_mixtral.MixtralDecoderLayer

        with accelerate.init_empty_weights():
            layer1 = layer_class(model_config, layer_idx)

        torch.set_default_dtype(original_dtype)

    # convert the layer to GPTQ
    sublayers_to_be_replaced = optimum.gptq.utils.get_layers(layer1)

    # config = transformers.AutoConfig.from_pretrained(model_name_or_path)
    if hasattr(model_config, "quantization_config"):
        modules_in_block_to_quantize = model_config.quantization_config.modules_in_block_to_quantize

        if modules_in_block_to_quantize is not None:
            layers_to_keep = sum(modules_in_block_to_quantize, [])
            for name in list(sublayers_to_be_replaced.keys()):
                if not any(name.endswith(layer) for layer in layers_to_keep):
                    # print(f"Quantization disabled for {name} (only modules_in_block_to_quantize={modules_in_block_to_quantize} are quantized)")
                    del sublayers_to_be_replaced[name]

    if quantizer is not None:
        quantizer._replace_by_quant_layers(layer1, names=sublayers_to_be_replaced)

    # select layer's items from the state_dict and fix prefices
    loaded_layer_state_dict = {k.replace(layer_prefix, ""): v for k, v in loaded_layer_state_dict.items() if k.startswith(layer_prefix)}

    # insert the loaded tensors into their places
    new_error_msgs, offload_index, state_dict_index = _load_state_dict_into_meta_model(
        model=layer1,
        state_dict=loaded_layer_state_dict,
        # loaded_state_dict_keys=list(loaded_layer_state_dict.keys()), # maybe we dont need this? because above already loaded_layer_state_dict
        start_prefix="",
        expected_keys=list(layer1.state_dict().keys()),
        device_map={"": device},
        unexpected_keys=None,  # passing `unexpected` for cleanup from quantization items
    )
    return layer1


# GPTQ-related code:


def load_gptq_offloaded_model(model_name, device_size=1, main_device=torch.device("cuda:0"), max_input_length=None):

    device_map = {
        "model.embed_tokens": "cuda:0",
        "model.layers": "meta",
        "model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }

    # load config
    config = transformers.AutoConfig.from_pretrained(model_name)
    config = transformers.LlamaModel._autoset_attn_implementation(config)  # fix config._attn_implementation
    # should be 'sdpa' if enabled / available, see model._check_and_enable_sdpa(...) also transformers.utils.is_torch_sdpa_available()

    assert (
        hasattr(config, "quantization_config") and config.quantization_config is not None
    ), "this  model is not quantized, use different function for offloaded model creation"
    q_config_dict = config.quantization_config
    if not isinstance(q_config_dict, dict):
        q_config_dict = q_config_dict.to_dict_optimum()
    q_config_dict["max_input_length"] = max_input_length
    q_config = GPTQConfig.from_dict(q_config_dict)
    config.quantization_config = q_config

    # load model with layers to meta, use patch to postpone post_init q4 creation
    post_init_model_original = optimum.gptq.quantizer.GPTQQuantizer.post_init_model
    optimum.gptq.quantizer.GPTQQuantizer.post_init_model = post_init_model_patched  # PATCH
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map=device_map, low_cpu_mem_usage=True, quantization_config=q_config)
    optimum.gptq.quantizer.GPTQQuantizer.post_init_model = post_init_model_original  # RESTORE

    quantizer = GPTQQuantizer.from_dict(q_config_dict)

    main_dtype = next(model.model.layers[0].parameters()).dtype

    resolved_archive_file = transformers.utils.hub.cached_file(model_name, filename="model.safetensors")

    # layer template for make_module()
    sample_layer = load_transformer_layer_gptq(layer_idx=0, model_file_path=resolved_archive_file, model_config=config, quantizer=quantizer, device="cpu")

    def make_module():
        module = copy.deepcopy(sample_layer)  # noqa  # no need to deepcopy if only 1 layer
        module.layer_idx = None
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    cache = OffoadingCache(make_module, device_size=device_size)  # <-- keep :device_size: modules on device
    del sample_layer

    for layer_idx in trange(model.config.num_hidden_layers):
        layer = load_transformer_layer_gptq(layer_idx=layer_idx, model_file_path=resolved_archive_file, model_config=config, quantizer=quantizer, device="cpu")
        module = ModuleWithStorage(layer.to(dtype=main_dtype))
        cache.add_module(uid=layer_idx, module=module)
        del module
        del layer

    # complete post_init(), create q4 objects for loaded_device_module_buffers
    for module, *_ in cache.loaded_device_module_buffers:
        module.module = quantizer.post_init_model(module.module)

    model.model.layers = OffloadedLayerIter(cache)

    return model


def post_init_model_patched(self, model):
    """
    # monkey patch to postpone q4 creation
    based on optimum.gptq.quantizer.GPTQQuantizer.post_init_model
    version for cpu
    """
    # print(f"{self.bits=}, {self.disable_exllama=}")
    if self.bits == 4 and not self.disable_exllama:
        patched_mode = True
        if get_device(model) == torch.device("cpu") or (hasattr(model, "hf_device_map") and any(d in model.hf_device_map for d in ["cpu", "disk"])):
            # raise ValueError(
            #     "Found modules on cpu/disk. Using Exllama or Exllamav2 backend requires all the modules to be on GPU."
            #     "You can deactivate exllama backend by setting `disable_exllama=True` in the quantization config object"
            # )
            patched_mode = True

    class StoreAttr(object):
        pass

    model.quantize_config = StoreAttr()
    model.quantize_config.desc_act = self.desc_act
    if not patched_mode:
        model = autogptq_post_init(model, use_act_order=self.desc_act)
    if (
        self.desc_act
        and (not self.disable_exllama and self.exllama_version == ExllamaVersion.ONE)
        and (self.max_input_length is not None)
        and getattr(model.config.quantization_config, "act_order", False)
        and (self.max_input_length is not None and self.max_input_length > model.config.max_length)
    ):
        model = exllama_set_max_input_length(model, self.max_input_length)
    return model


# Deepseek-related code:


def load_ds_offloaded_model(
    model_name: str,
    device_size: int = 3,
    main_device: torch.device = torch.device("cuda"),
    main_dtype: torch.dtype = torch.float16,
):
    """
    Load a DeepSeek MoE model (e.g., DeepSeek-V2-Lite) with CPU offloading.
    Handles heterogeneous architecture: layer 0 is dense, layers 1+ are MoE.
    """

    # --- Step 1: Load model with meta layers ---
    device_map = {
        "model.embed_tokens": "cuda:0",
        "model.layers": "meta",
        "model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    config = transformers.AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers

    # --- Step 2: Determine layer types ---
    # DeepSeek-V2-Lite: layer 0 is dense, others are MoE
    dense_layer_indices = [0]
    moe_layer_indices = list(range(1, num_layers))

    loader = Loader(model_name)

    # --- Step 3: Build cache for dense layers (usually just layer 0) ---
    if dense_layer_indices:
        def make_dense_module():
            with torch.device(main_device):
                original_dtype = torch.get_default_dtype()
                torch.set_default_dtype(torch.float16)
                module = type(model.model.layers[0])(config, layer_idx=0)
                torch.set_default_dtype(original_dtype)

            # module = deepcopy(sample_layer)
            module.layer_idx = None
            return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

        dense_cache = OffoadingCache(make_dense_module, device_size=min(1, device_size))
        dense_offsets = dense_cache.all_device_buffers[0].offsets
        for layer_idx in dense_layer_indices:
            layer_ = type(model.model.layers[0])(config, layer_idx=0)
            loader.fill_layer(layer_, layer_idx)
            module = ModuleWithStorage(layer_.to(dtype=main_dtype), offsets=dense_offsets)
            dense_cache.add_module(uid=layer_idx, module=module)
            del layer_
    else:
        dense_cache = None

    # --- Step 4: Build cache for MoE layers ---
    if moe_layer_indices:
        def make_moe_module():
            with torch.device(main_device):
                original_dtype = torch.get_default_dtype()
                torch.set_default_dtype(torch.float16)
                module = type(model.model.layers[1])(config, layer_idx=1) # [1] should be the same with [0], layer_idx whatsever
                torch.set_default_dtype(original_dtype)

            # module = deepcopy(sample_layer)
            module.layer_idx = None
            return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

        moe_device_size = max(1, device_size - (1 if dense_cache else 0))
        moe_cache = OffoadingCache(make_moe_module, device_size=moe_device_size)
        moe_offsets = moe_cache.all_device_buffers[0].offsets # its first in cache
        for layer_idx in moe_layer_indices:
            layer_ = type(model.model.layers[1])(config, layer_idx=1)
            loader.fill_layer(layer_, layer_idx)
            module = ModuleWithStorage(layer_.to(dtype=main_dtype), offsets=moe_offsets)
            moe_cache.add_module(uid=layer_idx, module=module)
            del layer_
    else:
        moe_cache = None

    # --- Step 5: Wrap into a heterogeneous iterator ---
    model.model.layers = HeterogeneousOffloadedLayerIter(
        dense_cache=dense_cache,
        moe_cache=moe_cache,
        total_layers=num_layers,
    )

    return model


class HeterogeneousOffloadedLayerIter(torch.nn.Module):
    def __init__(self, dense_cache, moe_cache, total_layers: int):
        super().__init__()
        self.dense_cache = dense_cache
        self.moe_cache = moe_cache
        self.total_layers = total_layers

    def __iter__(self):
        for layer_idx in range(self.total_layers):
            if layer_idx == 0 and self.dense_cache is not None:
                cache = self.dense_cache
            else:
                cache = self.moe_cache

            # Load the specific layer
            for uid, module in cache.load_modules(layer_idx):
                assert uid == layer_idx
                module.module.self_attn.layer_idx = layer_idx
                yield module

    def __getitem__(self, idx):
        # Optional: support indexing if needed
        raise NotImplementedError("Indexing not supported in heterogeneous offload")


def load_ds_offloaded_model_v2(
    model_name: str,
    device_size: int = 3,  # number of MoE layers to keep on GPU simultaneously
    main_device: torch.device = torch.device("cuda:0"),
    main_dtype: torch.dtype = torch.float16,
):
    """
    Load a DeepSeek MoE model (e.g., DeepSeek-V2-Lite) with:
      - Layer 0 (dense) always kept on GPU via device_map
      - Layers 1+ (MoE) offloaded to CPU and managed by OffoadingCache
    """
    config = transformers.AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers

    # --- Step 1: Build precise device_map ---
    device_map = {
        "model.embed_tokens": str(main_device),
        "model.norm": str(main_device),
        "lm_head": str(main_device),
    }
    # Explicitly place layer 0 on GPU, others on meta
    for i in range(num_layers):
        if i == 0:
            device_map[f"model.layers.{i}"] = str(main_device)
        else:
            device_map[f"model.layers.{i}"] = "meta"

    # --- Step 2: Load model with precise device placement ---
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    # --- Step 3: Prepare OffoadingCache for MoE layers (1 to num_layers-1) ---
    loader = Loader(model_name)
    moe_layer_indices = list(range(1, num_layers))

    if not moe_layer_indices:
        # Edge case: no MoE layers
        return model

    # Create template for MoE layer
    def make_moe_module():
        with torch.device(main_device):
            original_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float16)
            module = type(model.model.layers[1])(config, layer_idx=1)
            torch.set_default_dtype(original_dtype)
        module.layer_idx = None
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    moe_cache = OffoadingCache(make_moe_module, device_size=device_size)
    moe_offsets = moe_cache.all_device_buffers[0].offsets

    # Fill MoE layers into CPU storage
    for layer_idx in trange(1, num_layers, desc="Filling MoE layers"):
        with accelerate.init_empty_weights():
            layer_ = type(model.model.layers[1])(config, layer_idx=layer_idx)
        loader.fill_layer(layer_, layer_idx)
        module = ModuleWithStorage(layer_.to(dtype=main_dtype), offsets=moe_offsets)
        moe_cache.add_module(uid=layer_idx, module=module)
        del layer_

    # --- Step 4: Replace layers with hybrid iterator ---
    model.model.layers = HeterogeneousOffloadedLayerIterV2(
        dense_layer=model.model.layers[0],  # already on GPU!
        moe_cache=moe_cache,
        total_layers=num_layers,
    )

    return model


class HeterogeneousOffloadedLayerIterV2(torch.nn.Module):
    def __init__(self, dense_layer, moe_cache, total_layers: int):
        super().__init__()
        self.dense_layer = dense_layer  # real module on GPU
        self.moe_cache = moe_cache
        self.total_layers = total_layers

    def __iter__(self):
        yield self.dense_layer
        if self.moe_cache is not None:
            moe_uids = list(range(1, self.total_layers))
            for uid, module in self.moe_cache.load_modules(*moe_uids):
                module.module.self_attn.layer_idx = uid
                yield module

    def __len__(self):
        return self.total_layers

    def __getitem__(self, idx):
        if idx == 0:
            return self.dense_layer
        else:
            raise NotImplementedError("Indexing not supported for offloaded MoE layers. Use iteration.")


def load_ds_offloaded_model_v3(
    model_name: str,
    device_buffer_size: int = 16,
    main_device: torch.device = torch.device("cuda:0"),
    main_dtype: torch.dtype = torch.float16,
):
    # --- Step 0: Load full model on CPU to extract real weights ---
    print("Loading full model to CPU for weight extraction...")
    full_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="cpu",
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    config = transformers.AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.num_hidden_layers
    assert num_layers == 27, f"Expected 27 layers for DeepSeek-V2, got {num_layers}"

    # Hard-coded MoE layers for DeepSeek-V2 (Lite)
    moe_layer_ids = list(range(1, num_layers))  # layers 1 to 26

    # --- Step 1: Load base model with CPU init (non-MoE parts on GPU) ---
    device_map = {
        "model.embed_tokens": str(main_device),
        "model.norm": str(main_device),
        "lm_head": str(main_device),
    }
    for i in range(num_layers):
        device_map[f"model.layers.{i}"] = "cpu"

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    # --- Step 2: Prepare expert cache ---
    sample_moe_layer = full_model.model.layers[moe_layer_ids[0]].mlp
    num_experts = len(sample_moe_layer.experts)

    def make_device_module():
        module = deepcopy(sample_moe_layer.experts[0])
        return ModuleWithStorage(module.to(device=main_device, dtype=main_dtype))

    # Optional: auto-tune buffer size like in main()
    if device_buffer_size is None:
        num_experts_per_tok = getattr(sample_moe_layer, 'num_experts_per_tok', 2)
        estimated_unique = len(moe_layer_ids) * num_experts_per_tok * 2
        device_buffer_size = max(64, min(num_experts, estimated_unique))

    expert_cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=device_buffer_size,
        device=main_device,
    )

    # --- Step 3: Register all experts from full_model ---
    for layer_id in trange(moe_layer_ids[0], moe_layer_ids[-1] + 1, desc="Registering experts"):
        real_moe_layer = full_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert_module = deepcopy(real_moe_layer.experts[eid]).to(dtype=main_dtype)
            uid = (layer_id, eid)
            expert_cache.add_module(uid=uid, module=ModuleWithStorage(expert_module))

    # --- Step 4: Replace MoE layers with offload wrapper ---
    for layer_id in moe_layer_ids:
        real_moe_layer = full_model.model.layers[layer_id].mlp
        real_gate = real_moe_layer.gate  # Important: preserve gate!

        model.model.layers[layer_id].mlp = MoELayerWithOffload(
            real_moe_layer=real_moe_layer,
            layer_id=layer_id,
            expert_cache=expert_cache,
            device=main_device,
            dtype=main_dtype,
            real_gate=real_gate,
        ).to(main_device)

    model.eval()
    del full_model  # Free CPU memory
    return model


def load_ds_offloaded_model_v4(
    model_name: str,
    device_buffer_size: Optional[int] = None,
    main_device: torch.device = torch.device("cuda:0"),
    main_dtype: torch.dtype = torch.float16,
) -> torch.nn.Module:
    import transformers
    from copy import deepcopy
    from tqdm import trange
    from offloading.storage_wrapper import ModuleWithStorage
    from offloading.offload_engine import ExpertOffloadingCache, MoELayerWithOffload

    print(f"🔧 Loading DeepSeek-V2-Lite with MoE offloading...")

    config = transformers.AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    assert config.num_hidden_layers == 27
    moe_layer_ids = list(range(1, 27))

    # ✅ STEP 1: Load FULL model on CPU to get REAL experts (no meta!)
    print("📥 Loading full CPU model to extract experts...")
    full_cpu_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )
    num_experts = len(full_cpu_model.model.layers[1].mlp.experts)
    num_experts_per_tok = getattr(full_cpu_model.model.layers[1].mlp, 'num_experts_per_tok', 2)
    sample_expert = deepcopy(full_cpu_model.model.layers[1].mlp.experts[0])

    # ✅ STEP 2: Load main model with fine-grained device_map (experts not needed here)
    device_map = {
        "model.embed_tokens": str(main_device),
        "model.norm": str(main_device),
        "lm_head": str(main_device),
        "model.layers.0": str(main_device),
    }
    for i in moe_layer_ids:
        prefix = f"model.layers.{i}"
        device_map[f"{prefix}.self_attn"] = str(main_device)
        device_map[f"{prefix}.input_layernorm"] = str(main_device)
        device_map[f"{prefix}.post_attention_layernorm"] = str(main_device)
        device_map[f"{prefix}.mlp.gate"] = str(main_device)
        device_map[f"{prefix}.mlp.shared_experts"] = str(main_device)
        device_map[f"{prefix}.mlp.experts"] = "cpu"

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        low_cpu_mem_usage=True,
        torch_dtype=main_dtype,
        trust_remote_code=True,
    )

    # ✅ STEP 3: Determine buffer size
    if device_buffer_size is not None:
        final_buffer_size = device_buffer_size
        print(f"🎯 Using user-specified buffer size: {final_buffer_size}")
    else:
        estimated_unique = len(moe_layer_ids) * num_experts_per_tok * 2
        final_buffer_size = min(num_experts * len(moe_layer_ids), max(64, estimated_unique))
        print(f"🔍 Using estimated buffer size: {final_buffer_size}")

    # ✅ STEP 4: Create cache using safe template
    def make_device_module():
        return ModuleWithStorage(deepcopy(sample_expert).to(device=main_device, dtype=main_dtype))

    expert_cache = ExpertOffloadingCache(
        make_device_module=make_device_module,
        device_buffer_size=final_buffer_size,
        device=main_device,
    )

    # ✅ STEP 5: Register ALL experts from full_cpu_model (safe, no meta!)
    print("📥 Registering experts into cache...")
    for layer_id in trange(moe_layer_ids[0], moe_layer_ids[-1] + 1, desc="Experts"):
        moe_layer = full_cpu_model.model.layers[layer_id].mlp
        for eid in range(num_experts):
            expert = deepcopy(moe_layer.experts[eid]).to(dtype=main_dtype)
            expert_cache.add_module(uid=(layer_id, eid), module=ModuleWithStorage(expert))

    del full_cpu_model  # Free memory

    # ✅ STEP 6: Wrap MoE layers
    for layer_id in moe_layer_ids:
        original_mlp = model.model.layers[layer_id].mlp
        wrapped_mlp = MoELayerWithOffload(
            real_moe_layer=original_mlp,
            layer_id=layer_id,
            expert_cache=expert_cache,
            device=main_device,
            dtype=main_dtype,
        ).to(main_device)
        model.model.layers[layer_id].mlp = wrapped_mlp

    model.eval()
    print("✅ Model ready.")
    return model