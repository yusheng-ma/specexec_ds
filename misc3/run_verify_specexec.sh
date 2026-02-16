python misc3/verify_specexec_deepseek_correctness.py \
  --draft-model "TechxGenus/DeepSeek-V2-Lite-AWQ" \
  --target-model "deepseek-ai/DeepSeek-V2-Lite" \
  --draft-engine-class regular \
  --max-new-tokens 50 \
  --prompt "What is a Dyson Sphere?" \
  --offload \
  --ds-off-type v4 \
  --device-size 64