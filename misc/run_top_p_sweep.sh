#!/bin/bash

# ==========================================
# Top-P Sweep Script (Fixed Temperatures)
# Temperatures: 0.0, 0.6
# Top-P: 1.0, 0.9, 0.8, 0.7, 0.5
# ==========================================

# 1. 定義要測試的 Temperature
temps=(0.0 0.6)

# 2. 定義要測試的 Top-P (從 1.0 到 0.5)
# 注意：避免設為 0.0，以免觸發未定義行為
top_ps=(1.0 0.9 0.8 0.7 0.5)

# 3. 基礎參數
BASE_CMD="python run_exp.py \
    --gen_type SpecExecBase \
    --model_0 \"TechxGenus/DeepSeek-V2-Lite-AWQ\" \
    --model_1 \"deepseek-ai/DeepSeek-V2-Lite\" \
    --max_budget=\"1, 2, 4, 8\" \
    --n_tests=10 \
    --offload \
    --ds_off_type=\"v4\" \
    --device_size 64 \
    --loglevel INFO"

echo "🚀 開始執行 Top-P Sweep (Temp Fixed)..."
echo "----------------------------------------"

# 4. 雙重迴圈
for temp in "${temps[@]}"; do
    for top_p in "${top_ps[@]}"; do
        
        # 動態設定實驗名稱與輸出檔名
        # 範例：DS_sweep_t0.6_p0.9.txt
        SAFE_TEMP=$(echo $temp | sed 's/\./_/g') # 將 0.0 轉為 0_0 避免某些系統問題 (可選)
        EXP_NAME="DS_sample_offload_t${temp}_p${top_p}"
        OUTPUT_FILE="DS_sweep_t${temp}_p${top_p}.txt"

        echo "⏳ 執行：Temp=$temp, Top-P=$top_p"
        
        # 組合完整命令
        FULL_CMD="$BASE_CMD \
            --top_p $top_p \
            --temperature $temp \
            --exp_name=\"$EXP_NAME\" > $OUTPUT_FILE"

        # 執行命令
        eval $FULL_CMD
        
        # 檢查執行狀態
        if [ $? -eq 0 ]; then
            echo "✅ 完成 -> $OUTPUT_FILE"
        else
            echo "❌ 失敗！請檢查 $OUTPUT_FILE"
        fi
        
        echo "----------------------------------------"
    done
done

echo "🎉 所有 Sweep 任務結束！"
echo "💡 提示：可以使用以下命令快速比較結果："
echo "   grep '關鍵指標' DS_sweep_*.txt"