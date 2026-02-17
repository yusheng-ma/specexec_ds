python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --max_budget="1,2,4,8,16" \
    --n_tests=10 \
    --offload \
    --exp_name="test_fix" \
    --loglevel INFO > test_fix_default.txt

python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="1,2,4,8,16" \
    --n_tests=10 \
    --offload \
    --ds_off_type "v4" \
    --device_size 64 \
    --exp_name="test_fix" \
    --loglevel INFO  > test_fix_ds.txt