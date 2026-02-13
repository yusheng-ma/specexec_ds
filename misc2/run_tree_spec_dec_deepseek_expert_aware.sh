# Verify correlation first
# 验证 expert locality 和 acceptance rate 的相关性
python ./misc2/tree_speculative_decode_deepseek_expert_aware.py \
    --mode profile \
    --max-new-tokens 50 \
    --prompt "The future of artificial intelligence is"
# latency from kv cache clone... i know that

python ./misc2/tree_speculative_decode_deepseek_expert_aware.py \
    --mode correlation \
    --max-new-tokens 100

python ./misc2/tree_speculative_decode_deepseek_expert_aware.py \
    --mode compare \
    --expert-strategies none topk sliding hybrid \
    --expert-alpha 0.4 \
    --expert-beta 0.6 \
    --max-new-tokens 100

python ./misc2/tree_speculative_decode_deepseek_expert_aware.py \
    --mode benchmark \
    --expert-strategy hybrid \
    --expert-alpha 0.4 \
    --expert-beta 0.6 \
    --max-new-tokens 100
