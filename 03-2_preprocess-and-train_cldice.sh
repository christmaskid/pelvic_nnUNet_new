output_mode=" >"

LOGS=logs
mkdir -p LOGS

datasets=("1" "7")
DIV_PART=5 # folds
gpu_nos=("3" "4" "5" "6" "7") # GPU numbers for each fold
RESENC_SIZE="M" #"L"

for plan in "ExperimentPlanner" "nnUNetPlannerResEnc${RESENC_SIZE}"; do
    cmd="nnUNetv2_plan_experiment -d ${datasets[*]} -pl $plan"
    echo "Running: $cmd"
    eval $cmd
done

for plan in "nnUNetPlans" "nnUNetResEncUNet${RESENC_SIZE}Plans"; do
    for trainer in "nnUNetTrainer" "nnUNetTrainerDiceCLDiceLoss" "nnUNetTrainerLinearScheduledCLDiceLoss"; do

        # skip already done combinations
        if [[ "$plan" == "nnUNetPlans" ]] && [[ "$trainer" == "nnUNetTrainer" ]]; then
            continue
        fi

        pids=()
        for ds_num in ${datasets[@]}; do
            for DIV_ID in $(seq 0 $(($DIV_PART-1))); do
                logs="$LOGS/nnUNetv2_train_${plan}_${trainer}_00${ds_num}_${DIV_ID}.log"
                cmd="CUDA_VISIBLE_DEVICES=${gpu_nos[$DIV_ID]} nnUNetv2_train \
                    $ds_num 3d_fullres $DIV_ID \
                    -p $plan -tr $trainer > $logs 2>&1 &"
                echo "Running: $cmd"
                eval $cmd
                pids+=($!)
            done
        done

        echo ${pids[@]}
        for pid in ${pids[@]}; do
        # if any subprocess failed, exit with error
            wait $pid || exit 1
        done
    done
done