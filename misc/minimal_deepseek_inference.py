import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # add repo root to path
# minimal_deepseek_inference.py

import torch
from transformers import AutoTokenizer
from offloading.offload_model import load_ds_offloaded_model_v2  # adjust import path as needed

def main():
    MODEL_NAME = "deepseek-ai/DeepSeek-V2-Lite"  # or your local path
    DEVICE = torch.device("cuda:0")
    DTYPE = torch.float16
    DEVICE_SIZE = 2  # number of MoE layers to keep on GPU at once

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print("Loading offloaded model...")
    model = load_ds_offloaded_model_v2(
        model_name=MODEL_NAME,
        device_size=DEVICE_SIZE,
        main_device=DEVICE,
        main_dtype=DTYPE,
    )
    model.eval()

    # Example prompt
    prompt = "Explain quantum computing in simple terms."
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    print("Running inference...")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        next_token = torch.argmax(logits[:, -1, :], dim=-1)
        next_word = tokenizer.decode(next_token[0])
        print(f"Next token prediction: '{next_word}'")

    # Optional: generate a few tokens (greedy)
    print("\nGenerating short sequence (greedy)...")
    generated = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    print("Generated:", tokenizer.decode(generated[0], skip_special_tokens=True))

if __name__ == "__main__":
    main()