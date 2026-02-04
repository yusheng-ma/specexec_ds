#!/bin/bash
set -e

SCRIPT="./misc/n_layer_overhead_test.py"
TESTS=(1 4 8 12)

echo "Starting N-layer overhead tests..."
echo "Results will be saved to n_layer_results.txt"
echo "=========================================" > n_layer_results.txt

for n in "${TESTS[@]}"; do
    echo "Running test for N=$n ..."
    echo "-----------------------------------------" >> n_layer_results.txt
    echo "N = $n" >> n_layer_results.txt
    uv run python "$SCRIPT" --n-layers "$n" 2>&1 | tee -a n_layer_results.txt
    echo "" >> n_layer_results.txt
    # Optional: add small delay to let GPU memory clean up
    sleep 2
done

echo "All tests completed! See n_layer_results.txt for details."