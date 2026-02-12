# # 只看 inputs
# python ./misc2/tree_speculative_decode_deepseek.py --debug-inputs --max-new-tokens 10

# # 只看 layer 1 的 routing
# python ./misc2/tree_speculative_decode_deepseek.py --debug-routing --debug-routing-layers 1

# 看 inputs + layer 1 和 layer 3 的 routing
python ./misc2/tree_speculative_decode_deepseek.py \
    --debug-inputs --debug-routing \
    --debug-routing-layers 1 3 \
    --max-new-tokens 10

# 全部關閉（預設）
# python ./misc2/tree_speculative_decode_deepseek.py --mode benchmark

# python ./misc2/tree_speculative_decode_deepseek.py \
#       --target-model deepseek-ai/DeepSeek-V2-Lite \
#       --draft-model TechxGenus/DeepSeek-V2-Lite-AWQ \
#       --prompt "The future of artificial intelligence is" \
#       --max-new-tokens 100 \
#       --tree-width 3 \
#       --tree-depth 4 \
#       --max-draft-tokens 20 \
#       --temperature 0.6 \
#       --draft-temperature 0.2 \
#       --mode generate \
#       --verbose