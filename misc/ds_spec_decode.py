#!/usr/bin/env python3
"""
Speculative Decoding with DeepSeek-V2-Lite using SpecExecBase.

Draft: TechxGenus/DeepSeek-V2-Lite-AWQ
Target: deepseek-ai/DeepSeek-V2-Lite
"""

import os
import sys
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add project root to path (adjust if your specdec/ is in parent dir)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from specdec import SpecExecBase, utils
from offloading.offload_model import load_ds_offloaded_model_v4, load_ds_offloaded_model_v3
import engine  # Your engine.EngineRegular

device = torch.device("cuda:0")
logger = utils.get_logger()
logger.setLevel("INFO")

# 🔤 Hard-coded prompt (DeepSeek-V2 chat format)
PROMPT = """[INST] <<SYS>>
You are a helpful, respectful and honest assistant.
<</SYS>>

What is a Dyson Sphere? [\INST]
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--tree_max_len", type=int, default=4096)
    args = parser.parse_args()

    # 📦 Model names
    DRAFT_MODEL = "TechxGenus/DeepSeek-V2-Lite-AWQ"
    TARGET_MODEL = "deepseek-ai/DeepSeek-V2-Lite"

    # 🪵 Setup
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 🧠 Draft model (AWQ)
    logger.info(f"Loading draft model: {DRAFT_MODEL}")
    draft_model = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},  # ←←← 關鍵：全部放 cuda:0
        trust_remote_code=True,
    )
    draft_engine = engine.EngineRegular(draft_model, max_len=args.tree_max_len)

    # 🎯 Target model (FP16/BF16)
    logger.info(f"Loading target model: {TARGET_MODEL}")
    target_model = load_ds_offloaded_model_v4(
        model_name="deepseek-ai/DeepSeek-V2-Lite",
        device_buffer_size=64,          # 根據你的 trace 調整
        main_device=torch.device("cuda:0"),
    )
    target_engine = engine.EngineRegular(target_model, max_len=4096)

    # 🌳 Speculative decoder
    spec_decoder = SpecExecBase(
        draft_engine=draft_engine,
        target_engine=target_engine,
        tokenizer=tokenizer,
    )

    # ⚡ Generate
    logger.info("Starting speculative decoding...")
    _ = spec_decoder.generate(
        prompt=PROMPT,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        verbose_output=args.verbose,
        # SpecExecBase parameters
        max_budget=64,
        max_beam_len=8,
        max_n_beams=32,
        max_branch_width=16,
        min_log_prob=-15.0,
        decay_factor=0.95,
        temperature=1.0,
        top_p=1.0,
    )

    # 📝 Output
    generated_ids = spec_decoder.prefix_tokens[spec_decoder.original_num_tokens:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print("\n" + "=" * 80)
    print("✅ Generated Answer:")
    print(generated_text)
    print("=" * 80)

    # 📊 Summary
    s = spec_decoder.summary
    print("\n📊 Performance Summary:")
    print(f"  Tokens generated: {s['new_tokens']}")
    print(f"  Iterations:       {s['iters']}")
    print(f"  Gen rate:         {s['gen_rate']} tokens/iter")
    print(f"  Speed:            {s['speed']} tokens/sec")
    print(f"  Avg tree size:    {s['tree_size']}")
    print(f"  VRAM used:        {s['mem_use']} GB")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()