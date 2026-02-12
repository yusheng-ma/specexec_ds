python run_exp.py \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --top_p 0.9 \
    --temperature 0.6 \
    --offload \
    --ds_off_type="v4" \
    --zero \
    --n_tests=10 \
    --device_size 64 \
    --loglevel INFO > DS_temp5.txt
    
python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="1, 2, 4, 8, 16, 32, 64" \
    --n_tests=10 \
    --offload \
    --ds_off_type="v4" \
    --exp_name="DS_sample_offload" \
    --device_size 64 \
    --loglevel INFO > DS_temp3.txt