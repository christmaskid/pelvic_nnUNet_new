output_mode=" >"
RESENC_SIZE="M" # "L"
# list of datasets as "input_path|dataset_num|dataset_name"
if [[ "$1" == "1" ]]; then
    datasets=("1" "7")
    RESENC_SIZE="L"
elif [[ "$1" == "2" ]]; then
    datasets=("3" "5" "6") # later when we have the predictions from dataset 001 results for these datasets
    # 1, 7 can use L; 3, 5, 6 can only use M due to memory limit
elif [[ "$1" == "DEBUG" ]]; then
    datasets=("7" "3" "5" "6") # all datasets
elif [[ "$1" == "continue" ]]; then
    datasets=("7" "3" "5" "6") # all datasets
    output_mode=" --c >>"
else
    exit 1
fi

LOGS=logs
mkdir -p LOGS

DIV_PART=5 # folds
gpu_nos=("3" "4" "5" "6" "7") # GPU numbers for each fold

cmd="nnUNetv2_plan_experiment -d ${datasets[*]} -pl nnUNetPlannerResEnc${RESENC_SIZE}"
echo "Running: $cmd"
eval $cmd

    
for ds_num in ${datasets[@]}; do
    pids=()
    for DIV_ID in $(seq 0 $(($DIV_PART-1))); do
        logs="$LOGS/nnUNetv2_train_resenc-00${ds_num}_${DIV_ID}.log"
        cmd="CUDA_VISIBLE_DEVICES=${gpu_nos[$DIV_ID]} nnUNetv2_train \
            $ds_num 3d_fullres $DIV_ID \
            -p nnUNetResEncUNet${RESENC_SIZE}Plans > $logs 2>&1 &"
        echo "Running: $cmd"
        eval $cmd
        pids+=($!)
    done
    for pid in ${pids[@]}; do
        wait $pid
    done
done
