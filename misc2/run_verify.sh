# 先用小模型 + 短 prompt 快速驗證
python ./misc2/verify_correctness.py \
    --target-model Qwen/Qwen2.5-7B-Instruct \
    --draft-model  Qwen/Qwen2.5-0.5B-Instruct \
    --max-new-tokens 50 \
    --topk 4 \
    --max-depth 3