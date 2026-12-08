nnUNet_raw="/data/b09401064/nnUNet_dataset/nnUNet_raw"
nnUNet_preprocessed="/data/b09401064/nnUNet_dataset/nnUNet_preprocessed"
nnUNet_results="/data/b09401064/nnUNet_dataset/nnUNet_results"
output_mode=" >"

datasets=("7" "1")
DIV_PART=5 # folds
task_name="PrimusM"
gpu_nos=("0" "1" "2" "3" "4") # GPU numbers for each fold

planner_name="ExperimentPlanner"
plan_name="nnUNetPlans"
trainer_names=("nnUNet_PrimusV3S_Trainer" "nnUNet_PrimusV2M_Trainer" "nnUNet_Primus_M_Trainer")

mkdir -p logs

# preprocess_cmd="nnUNetv2_plan_experiment -d ${datasets[@]} -pl ${planner_name}"
# echo "Running: $preprocess_cmd"
# eval $preprocess_cmd
# repreprocess_cmd="nnUNetv2_extract_sampling_locations -d ${datasets[@]} -pl ${plan_name}"
# echo "Running: $repreprocess_cmd"
# eval $repreprocess_cmd

for ds_num in ${datasets[@]}; do
    for trainer_name in ${trainer_names[@]}; do

        if [[ "$ds_num" == "7" ]] && [[ "$trainer_name" == "nnUNet_PrimusV3S_Trainer" ]]; then
            continue
        fi
    
        echo "Using trainer: $trainer_name"
        
        pids=()
        for DIV_ID in $(seq 0 $(($DIV_PART-1))); do
            logs="logs/nnUNetv2_train_${trainer_name}-00${ds_num}_${DIV_ID}.log"
            cmd="CUDA_VISIBLE_DEVICES=$((${gpu_nos[$DIV_ID]})) nnUNet_compile=false \
                nnUNetv2_train $ds_num 3d_fullres $DIV_ID \
                -p ${plan_name} -tr ${trainer_name} $output_mode $logs 2>&1 &"
            echo "Running: $cmd"
            eval $cmd
            pids+=($!)
        done

        echo ${pids[@]}
        for pid in ${pids[@]}; do
            wait $pid
        done
    done
done

## Remove processed data to save space
# for ds_num in ${datasets[@]}; do
#     cmd="rm ${nnUNet_preprocessed}/Dataset00${ds_num}* -rf"
#     echo "Running: $cmd"
#     eval $cmd
# done