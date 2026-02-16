python misc3/verify_specexec_temperature_experiment.py \
    --draft-model "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
    --target-model "meta-llama/Llama-2-7b-chat-hf" \
    --temperature 0.0 --draft-temperature 0.0 --repeats 3

# python misc3/verify_specexec_temperature_experiment.py \
#     --draft-model "TechxGenus/DeepSeek-V2-Lite-AWQ" \
#     --target-model "deepseek-ai/DeepSeek-V2-Lite" \
#     --temperature 0.0 --draft-temperature 0.0 --repeats 3 \
#     --offload --ds-off-type v4 --device-size 64
