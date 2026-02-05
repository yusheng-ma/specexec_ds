# baseline: default offload, device_size means # of expert not layer
export CUDA_VISIBLE_DEVICES=1
python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="4" \
    --n_tests=10 \
    --offload \
    --ds_off_type="v1" \
    --exp_name="ds_offload_compare"

python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="4" \
    --n_tests=10 \
    --offload \
    --ds_off_type="v2" \
    --exp_name="ds_offload_compare"

python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="4" \
    --n_tests=10 \
    --offload \
    --ds_off_type="v3" \
    --exp_name="ds_offload_compare" \
    --device_size 64

python run_exp.py \
    --top_p 0.9 \
    --temperature 0.6 \
    --gen_type SpecExecBase \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --max_budget="4" \
    --n_tests=10 \
    --offload \
    --ds_off_type="v4" \
    --exp_name="ds_offload_compare" \
    --device_size 64