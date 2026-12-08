nnUNet_raw="/data/b09401064/nnUNet_dataset/nnUNet_raw"
nnUNet_prediction="/data/b09401064/nnUNet_dataset/nnUNet_predictions_500"
mkdir -p $nnUNet_prediction

PLAN_NAME=${3:-"nnUNetPlans"} # nnUNetPlansResEncM, nnUNetPlansResEncL

# list of datasets as "train|test"
if [[ "$1" == "1" ]]; then
    test_cases=("global" "IPA" "gt|gt" "gt|pred") # 
elif [[ "$1" == "2" ]]; then
    test_cases=("pred|gt" "pred|pred" "mixed|gt" "mixed|pred")
elif [[ "$1" == "DEBUG" ]]; then
    test_cases=("gt|gt" "gt|pred" "pred|gt" "pred|pred" "mixed|gt" "mixed|pred") # 
else
    exit 1
fi

declare -A mode_to_directory=( 
["gt"]="Dataset003_PelvicIPA" 
["pred"]="Dataset005_PelvicIPAPredInput" 
["mixed"]="Dataset006_PelvicIPAMixedInput" 
["global"]="Dataset001_Pelvic" 
["IPA"]="Dataset007_IPA"
)
image_dir="imagesTs"
declare -A mode_to_dsnum=(["gt"]="3" ["pred"]="5" ["mixed"]="6" ["global"]="1" ["IPA"]="7")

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
    OUTPUT_DIR="${nnUNet_prediction}/${test_case}"
    mkdir -p "$OUTPUT_DIR"
    echo "$INPUT_DIR; $(ls -l $INPUT_DIR/*.nii.gz | wc -l)"
    echo $OUTPUT_DIR

    cmd="nohup python stenosis_detection_pipeline.py \
        --input_img_dir $INPUT_DIR --input_mask_dir $OUTPUT_DIR \
        --output_dir $OUTPUT_DIR/htmls/ \
        --skeletonize_mode skimage --smooth_path  \
        --diameter_smoothing --diameter_smooth_window 9 \
        --predict_diameter_mode local_maximum  --predict_diameter_local_maximum_iter 3 \
        --angles_deg_interval 15 \
        --refine_mask --interactive > $OUTPUT_DIR/htmls/log &"
    echo $cmd
    eval $cmd

done
