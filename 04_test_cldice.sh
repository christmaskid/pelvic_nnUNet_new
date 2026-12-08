nnUNet_raw="/data/b09401064/nnUNet_dataset/nnUNet_raw"
nnUNet_prediction="/data/b09401064/nnUNet_dataset/nnUNet_predictions"
nnUNet_results="/data/b09401064/nnUNet_dataset/nnUNet_results"
mkdir -p $nnUNet_prediction
mkdir -p $nnUNet_results

DIV_PART=5
gpu_nos=("3" "4" "5" "6" "7") # GPU numbers for each fold
PLAN_NAMES=("nnUNetPlans" "nnUNetResEncUNetMPlans") # , nnUNetPlansResEncL
TRAINER_NAMES=("nnUNetTrainer" "nnUNetTrainerDiceCLDiceLoss" "nnUNetTrainerLinearScheduledCLDiceLoss")
test_cases=("global" "IPA")

# list of datasets as "train|test"
if [[ "$1" == "DEBUG" ]]; then
    PLAN_NAMES=("nnUNetResEncUNetMPlans") #("nnUNetPlans")
else
    exit 1
fi
echo "Test cases: ${test_cases[@]}"

RUN_MODE=${2:-"all"} # prediction, metrics, all
if [[ $RUN_MODE == "prediction" ]]; then
    echo "Running prediction only"
    RUN_PREDICTION=true
    RUN_METRICS=false
elif [[ $RUN_MODE == "metrics" ]]; then
    echo "Running metrics only"
    RUN_PREDICTION=false
    RUN_METRICS=true
else
    RUN_PREDICTION=true
    RUN_METRICS=true
fi

declare -A mode_to_directory=( 
["global"]="Dataset001_Pelvic" 
["IPA"]="Dataset007_IPA"
)
image_dir="imagesTs"
declare -A mode_to_dsnum=(["global"]="1" ["IPA"]="7")
ckpt_name="checkpoint_best.pth"

for plan in ${PLAN_NAMES[@]}; do
    echo "Using plan: $PLAN_NAME"
    for trainer in "nnUNetTrainer" "nnUNetTrainerDiceCLDiceLoss" "nnUNetTrainerLinearScheduledCLDiceLoss"; do
        
        for test_case in ${test_cases[@]}; do
            echo $test_case

            if [[ "$test_case" == *"|"* ]]; then
                IFS='|' read -r TRAIN_MODE TEST_MODE <<< "$test_case"
                test_case="${TRAIN_MODE}_train_${TEST_MODE}_test"
            else
                TRAIN_MODE=$test_case
                TEST_MODE=$test_case
            fi
            
            INPUT_DIR="${nnUNet_raw}/${mode_to_directory[$TEST_MODE]}/${image_dir}"
            OUTPUT_DIR="${nnUNet_prediction}/${test_case}_${plan}_${trainer}"
            mkdir -p "$OUTPUT_DIR"
            echo "$INPUT_DIR; $(ls -l $INPUT_DIR/*.nii.gz | wc -l)"
            echo $OUTPUT_DIR

            if [[ "$RUN_PREDICTION" == true ]]; then
                echo "Running prediction"
            
                pids=()
                for DIV_ID in $(seq 0 $(($DIV_PART-1))); do
                    mkdir -p "$OUTPUT_DIR"
                    log="$OUTPUT_DIR/nnUNetv2_predict-${test_case}-part${DIV_ID}.log"
                    echo "Launching part $DIV_ID -> $log"
                    cmd="CUDA_VISIBLE_DEVICES=$((${gpu_nos[$DIV_ID]})) nnUNetv2_predict \
                        -i $INPUT_DIR -o $OUTPUT_DIR -p $plan -tr $trainer \
                        -d ${mode_to_dsnum[$TRAIN_MODE]} -c 3d_fullres -chk $ckpt_name \
                        -num_parts $DIV_PART -part_id $DIV_ID > $log 2>&1 &"
                    echo "Running: $cmd"
                    echo $cmd >> $log
                    eval $cmd
                    pids+=($!)
                done

                for pid in ${pids[@]}; do
                    wait $pid
                done
            else
                echo "Skipping prediction"
            fi

            if [[ "$RUN_METRICS" == true ]]; then
                echo "Running metrics"

                # Testing metrics
                if [[ "$test_case" == "global" ]]; then
                    GT_MODE="global"
                else
                    GT_MODE="IPA"
                fi

                log="$OUTPUT_DIR/${test_case}-stats.log"
                cmd_test1="nohup python test.py $OUTPUT_DIR 0 $GT_MODE >> $log 2>&1 &"
                cmd_test2="nohup python test.py $OUTPUT_DIR 2 $GT_MODE >> $log 2>&1 &"
                echo "Running: $cmd_test1"
                eval $cmd_test1
                if [[ "$test_case" == *"IPA"* ]]; then
                    echo "Running: $cmd_test2"
                    eval $cmd_test2
                fi
            else
                echo "Skipping metrics"
            fi
        done
    done
done