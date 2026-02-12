python ./misc2/minimal_tree_spec_decode.py \
    --target-model Qwen/Qwen2.5-7B-Instruct \
    --draft-model  Qwen/Qwen2.5-0.5B-Instruct \
    --prompt "What is speculative decoding?" \
    --topk 4 --max-depth 4 --max-new-tokens 128 --temperature 0.6
