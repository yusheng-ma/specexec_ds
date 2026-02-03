python misc/expert_offload_prefetch.py --baseline auto
python misc/expert_offload_prefetch.py --prefetch --max-new-tokens 20 --report-hit-rate --show-device-map
python misc/expert_offload_prefetch.py --max-new-tokens 20 --report-hit-rate --show-device-map