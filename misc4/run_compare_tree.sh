python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --max_budget="8" \
    --n_tests=10 \
    --offload \
    --exp_name="compare_tree" \
    --loglevel INFO \
    --visualize-draft \
    --visualize-ascii \
    --visualize-accept > temp_compare_tree_8.txt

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
    --visualize-accept > temp_compare_tree_4.txt