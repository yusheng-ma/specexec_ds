python ./misc2/tree_speculative_decode_deepseek_expert_aware_simulated.py \
    --mode profile \
    --simulate-expert-cache \
    --max-resident-experts 192 \
    --expert-size-mb 45.0 \
    --bandwidth-gbps 16.0 \
    --max-new-tokens 50

python ./misc2/tree_speculative_decode_deepseek_expert_aware_simulated.py \
    --mode correlation \
    --simulate-expert-cache \
    --max-resident-experts 192 \
    --max-new-tokens 100

python ./misc2/tree_speculative_decode_deepseek_expert_aware_simulated.py \
    --mode profile \
    --simulate-expert-cache \
    --max-resident-experts 256 \
    --expert-size-mb 45.0 \
    --bandwidth-gbps 16.0 \
    --max-new-tokens 50

python ./misc2/tree_speculative_decode_deepseek_expert_aware_simulated.py \
    --mode correlation \
    --simulate-expert-cache \
    --max-resident-experts 256 \
    --max-new-tokens 100