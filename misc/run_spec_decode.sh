python ./misc/ds_spec_decode.py \
    --prefetch golden \
    --golden-trace ./misc/specdec_routing_trace.json --max_new_tokens 20 --verbose --report

python ./misc/ds_spec_decode.py --prefetch awq --max_new_tokens 20 --verbose --report

python ./misc/ds_spec_decode.py --max_new_tokens 20 --verbose
# python ./misc/ds_spec_decode.py --gen-trace --max_new_tokens 20