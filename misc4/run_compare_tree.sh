python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --max_budget="4" \
    --n_tests=10 \
    --offload \
    --exp_name="compare_tree" \
    --loglevel INFO \
    --visualize-draft \
    --visualize-ascii \
    --visualize-accept

# python run_exp.py \
#     --top_p 0.9 \
#     --temperature 0.6 \
#     --gen_type SpecExecBase \
#     --max_budget="1, 2, 4, 8, 16" \
#     --n_tests=10 \
#     --offload \
#     --exp_name="compare_tree" \
#     --loglevel INFO \
#     --visualize-draft \
#     --visualize-ascii
