python misc/expert_offload_prefetch.py --baseline auto
python misc/expert_offload_prefetch.py --baseline cpu
python misc/expert_offload_prefetch.py --prefetch --max-new-tokens 20 --report-hit-rate --device_buffer_size 1024 --report-prefetch-count
python misc/expert_offload_prefetch.py --max-new-tokens 20 --report-hit-rate --device_buffer_size 1024