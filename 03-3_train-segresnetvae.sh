nnUNet_raw="/data/b09401064/nnUNet_dataset/nnUNet_raw"
nnUNet_preprocessed="/data/b09401064/nnUNet_dataset/nnUNet_preprocessed"
nnUNet_results="/data/b09401064/nnUNet_dataset/nnUNet_results"
output_mode=" >"

datasets=("1" "7")
DIV_PART=5 # folds
task_name="segresnetvae"
trainer_names=("nnUNetTrainerSegResNetVAE" "nnUNetTrainerSegResNetVAE_DiceCLDiceLoss") # trainer names for each fold
gpu_nos=("3" "4" "5" "6" "7") # GPU numbers for each fold

mkdir -p logs

for ds_num in ${datasets[@]}; do
    for trainer_name in ${trainer_names[@]}; do
        echo "Training task: $task_name, dataset: $ds_num, trainer: $trainer_name"
            
        pids=()
        for DIV_ID in $(seq 0 $(($DIV_PART-1))); do
            logs="logs/nnUNetv2_train_${trainer_name}-00${ds_num}_${DIV_ID}.log"
            cmd="CUDA_VISIBLE_DEVICES=$((${gpu_nos[$DIV_ID]})) nnUNet_compile=false \
                nnUNetv2_train $ds_num 3d_fullres $DIV_ID \
                -p nnUNetPlans -tr $trainer_name $output_mode $logs 2>&1 &"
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