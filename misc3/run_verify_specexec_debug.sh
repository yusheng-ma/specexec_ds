  python misc3/verify_specexec_deepseek_debug_forward.py \
    --draft-model "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --target-model "deepseek-ai/DeepSeek-V2-Lite" \
    --offload --ds-off-type v4 --device-size 64 \
    --max-budget 4 --max-beam-len 8 --max-n-beams 32 --max-branch-width 16 \
    --debug-forward
