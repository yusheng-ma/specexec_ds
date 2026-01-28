# python run_exp.py --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" --model_1 "deepseek-ai/DeepSeek-V2-Lite" --offload --zero --n_tests=1 --loglevel INFO

# next step
# python run_exp.py --gen_type SpecExecBase --max_budget="16" --n_tests=1 --offload --exp_name="random"
# python run_exp.py --gen_type SpecExecBase --model_0 "TheBloke/Mistral-7B-Instruct-v0.2-GPTQ" --model_1 "TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ" --max_budget="16" --n_tests=1 --offload --exp_name="random"

# CUDA_LAUNCH_BLOCKING=1 python run_exp.py --gen_type SpecExecBase --max_budget="16" --n_tests=1 --offload --exp_name="random" --loglevel DEBUG
# CUDA_LAUNCH_BLOCKING=1 python run_exp.py --gen_type SpecExecBase --model_0 "TinyLlama/TinyLlama-1.1B-Chat-v1.0" --model_1 "TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ" --max_budget="16" --n_tests=1 --offload --exp_name="random" --loglevel DEBUG

# CUDA_LAUNCH_BLOCKING=1 python run_exp.py --gen_type SpecExecBase --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" --model_1 "TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ" --max_budget="16" --n_tests=1 --offload --exp_name="random" --loglevel DEBUG
# CUDA_LAUNCH_BLOCKING=1 python run_exp.py --gen_type SpecExecBase --model_0 "TinyLlama/TinyLlama-1.1B-Chat-v1.0" --model_1 "deepseek-ai/DeepSeek-V2-Lite" --max_budget="16" --n_tests=1 --offload --exp_name="random" --loglevel DEBUG

CUDA_LAUNCH_BLOCKING=1 python run_exp.py --gen_type SpecExecBase --model_0 "TechxGenus/DeepSeek-V2-Lite-AWQ" --model_1 "deepseek-ai/DeepSeek-V2-Lite" --max_budget="16" --n_tests=1 --offload --exp_name="DS_sample_offload" --loglevel DEBUG