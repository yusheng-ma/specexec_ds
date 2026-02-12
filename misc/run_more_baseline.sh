export CUDA_VISIBLE_DEVICES=1
python run_exp.py \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --top_p 0.9 \
    --temperature 0.6 \
    --offload \
    --ds_off_type="v3" \
    --zero \
    --n_tests=10 \
    --device_size 64 \
    --loglevel INFO > DS_temp5_v3.txt

python run_exp.py \
    --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" \
    --model_1 "deepseek-ai/DeepSeek-V2-Lite" \
    --top_p 0.9 \
    --temperature 0.6 \
    --offload \
    --ds_off_type="v2" \
    --zero \
    --n_tests=10 \
    --loglevel INFO > DS_temp5_v2.txt
