# baseline: default offload
python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="4" \
    --n_tests=1 \
    --offload \
    --exp_name="default_offload_v2" \
    --loglevel INFO
