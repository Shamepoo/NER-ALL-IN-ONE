#!/bin/bash
# Complete Medical NER Pipeline - Run all steps sequentially

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
MEDICAL_CORPUS_DIR=""
NER_DATA_PATH=""
TEST_DATA_PATH=""
SKIP_PRETRAIN=false
SKIP_FINETUNE=false
SKIP_ENSEMBLE=false
SKIP_DISTILLATION=false
SKIP_EVALUATION=false

# Function to show usage
show_usage() {
    echo "Medical NER Complete Pipeline"
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Required Options:"
    echo "  -m, --medical-corpus DIR    Medical corpus directory for pretraining"
    echo "  -n, --ner-data FILE         NER training data file"
    echo ""
    echo "Optional:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -t, --test-data FILE        Test data file for evaluation"
    echo ""
    echo "Skip Steps:"
    echo "  --skip-pretrain             Skip pretraining step"
    echo "  --skip-finetune             Skip finetuning step"
    echo "  --skip-ensemble             Skip ensemble creation step"
    echo "  --skip-distillation         Skip knowledge distillation step"
    echo "  --skip-evaluation           Skip evaluation step"
    echo ""
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --medical-corpus data/medical_corpus --ner-data data/train.txt --test-data data/test.txt"
    echo ""
    echo "To resume from a specific step, use skip options:"
    echo "  $0 --skip-pretrain --skip-finetune --ner-data data/train.txt  # Start from ensemble"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -m|--medical-corpus)
            MEDICAL_CORPUS_DIR="$2"
            shift 2
            ;;
        -n|--ner-data)
            NER_DATA_PATH="$2"
            shift 2
            ;;
        -t|--test-data)
            TEST_DATA_PATH="$2"
            shift 2
            ;;
        --skip-pretrain)
            SKIP_PRETRAIN=true
            shift
            ;;
        --skip-finetune)
            SKIP_FINETUNE=true
            shift
            ;;
        --skip-ensemble)
            SKIP_ENSEMBLE=true
            shift
            ;;
        --skip-distillation)
            SKIP_DISTILLATION=true
            shift
            ;;
        --skip-evaluation)
            SKIP_EVALUATION=true
            shift
            ;;
        -h|--help)
            show_usage
            ;;
        *)
            echo "Unknown option: $1"
            show_usage
            ;;
    esac
done

# Validate required arguments (unless skipping)
if [ "$SKIP_PRETRAIN" = false ] && [ -z "$MEDICAL_CORPUS_DIR" ]; then
    echo "Error: Medical corpus directory is required (or use --skip-pretrain)"
    show_usage
fi

if [ -z "$NER_DATA_PATH" ]; then
    echo "Error: NER data file is required"
    show_usage
fi

# Make scripts executable
chmod +x scripts/*.sh

echo "================================================="
echo "MEDICAL NER COMPLETE PIPELINE"
echo "================================================="
echo "Configuration:"
echo "  Config file: $CONFIG_FILE"
echo "  Medical corpus: ${MEDICAL_CORPUS_DIR:-'[SKIPPED]'}"
echo "  NER data: $NER_DATA_PATH"
echo "  Test data: ${TEST_DATA_PATH:-'[NOT PROVIDED]'}"
echo ""
echo "Pipeline steps:"
echo "  1. Pretraining: $([ "$SKIP_PRETRAIN" = true ] && echo 'SKIP' || echo 'RUN')"
echo "  2. Finetuning: $([ "$SKIP_FINETUNE" = true ] && echo 'SKIP' || echo 'RUN')"
echo "  3. Ensemble: $([ "$SKIP_ENSEMBLE" = true ] && echo 'SKIP' || echo 'RUN')"
echo "  4. Distillation: $([ "$SKIP_DISTILLATION" = true ] && echo 'SKIP' || echo 'RUN')"
echo "  5. Evaluation: $([ "$SKIP_EVALUATION" = true ] && echo 'SKIP' || echo 'RUN')"
echo "================================================="

# Check if we can write to outputs directory
mkdir -p outputs
if [ ! -w outputs ]; then
    echo "Error: Cannot write to outputs directory"
    exit 1
fi

# Start timestamp
START_TIME=$(date)
echo "Pipeline started at: $START_TIME"
echo ""

# Step 1: Pretraining
if [ "$SKIP_PRETRAIN" = false ]; then
    echo "STEP 1/5: Running pretraining..."
    ./scripts/01_pretrain_models.sh --config "$CONFIG_FILE" --data-dir "$MEDICAL_CORPUS_DIR"
    echo "✓ Pretraining completed"
    echo ""
else
    echo "STEP 1/5: Skipping pretraining (as requested)"
    # Check if pretrained models exist
    if [ ! -d "outputs/pretrained_models" ] || [ -z "$(ls -A outputs/pretrained_models 2>/dev/null)" ]; then
        echo "Warning: No pretrained models found in outputs/pretrained_models"
        echo "This may cause issues in subsequent steps"
    fi
    echo ""
fi

# Step 2: Finetuning
if [ "$SKIP_FINETUNE" = false ]; then
    echo "STEP 2/5: Running finetuning..."
    ./scripts/02_finetune_ner.sh --config "$CONFIG_FILE" --ner-data "$NER_DATA_PATH"
    echo "✓ Finetuning completed"
    echo ""
else
    echo "STEP 2/5: Skipping finetuning (as requested)"
    # Check if finetuned models exist
    if [ ! -d "outputs/finetuned_models" ] || [ -z "$(ls -A outputs/finetuned_models 2>/dev/null)" ]; then
        echo "Warning: No finetuned models found in outputs/finetuned_models"
        echo "This may cause issues in subsequent steps"
    fi
    echo ""
fi

# Step 3: Ensemble Creation
if [ "$SKIP_ENSEMBLE" = false ]; then
    echo "STEP 3/5: Creating ensemble..."
    ENSEMBLE_ARGS="--config $CONFIG_FILE"
    if [ -n "$TEST_DATA_PATH" ]; then
        ENSEMBLE_ARGS="$ENSEMBLE_ARGS --test-data $TEST_DATA_PATH"
    fi
    ./scripts/03_create_ensemble.sh $ENSEMBLE_ARGS
    echo "✓ Ensemble creation completed"
    echo ""
else
    echo "STEP 3/5: Skipping ensemble creation (as requested)"
    if [ ! -f "outputs/ensemble/ensemble_config.yaml" ]; then
        echo "Warning: No ensemble configuration found"
        echo "This may cause issues in subsequent steps"
    fi
    echo ""
fi

# Step 4: Knowledge Distillation
if [ "$SKIP_DISTILLATION" = false ]; then
    echo "STEP 4/5: Running knowledge distillation..."
    DISTILL_ARGS="--config $CONFIG_FILE --ner-data $NER_DATA_PATH"
    if [ -n "$TEST_DATA_PATH" ]; then
        DISTILL_ARGS="$DISTILL_ARGS --test-data $TEST_DATA_PATH"
    fi
    ./scripts/04_knowledge_distillation.sh $DISTILL_ARGS
    echo "✓ Knowledge distillation completed"
    echo ""
else
    echo "STEP 4/5: Skipping knowledge distillation (as requested)"
    if [ ! -d "outputs/distilled_model" ]; then
        echo "Warning: No distilled model found"
        echo "This may cause issues in evaluation step"
    fi
    echo ""
fi

# Step 5: Evaluation
if [ "$SKIP_EVALUATION" = false ]; then
    echo "STEP 5/5: Running evaluation..."
    if [ -n "$TEST_DATA_PATH" ]; then
        ./scripts/05_evaluate_models.sh --config "$CONFIG_FILE" --test-data "$TEST_DATA_PATH" --benchmark
        echo "✓ Evaluation completed"
    else
        echo "Skipping evaluation: No test data provided"
    fi
    echo ""
else
    echo "STEP 5/5: Skipping evaluation (as requested)"
    echo ""
fi

# End timestamp and summary
END_TIME=$(date)
echo "================================================="
echo "PIPELINE COMPLETED!"
echo "================================================="
echo "Started: $START_TIME"
echo "Ended: $END_TIME"
echo ""

# Show final results summary
echo "Final Results Summary:"
echo "======================="

# Show created models and their sizes
echo ""
echo "Created Models:"
if [ -d "outputs/pretrained_models" ] && [ "$(ls -A outputs/pretrained_models 2>/dev/null)" ]; then
    echo "  Pretrained models:"
    find outputs/pretrained_models -maxdepth 1 -type d -name "*-medical" | while read -r dir; do
        size=$(du -sh "$dir" 2>/dev/null | cut -f1)
        name=$(basename "$dir")
        echo "    - $name ($size)"
    done
fi

if [ -d "outputs/finetuned_models" ] && [ "$(ls -A outputs/finetuned_models 2>/dev/null)" ]; then
    echo "  Finetuned models:"
    find outputs/finetuned_models -maxdepth 1 -type d -name "*-ner" | while read -r dir; do
        size=$(du -sh "$dir" 2>/dev/null | cut -f1)
        name=$(basename "$dir")
        echo "    - $name ($size)"
    done
fi

if [ -d "outputs/distilled_model" ]; then
    size=$(du -sh "outputs/distilled_model" 2>/dev/null | cut -f1)
    echo "  Student model: distilled_model ($size)"
fi

# Show evaluation results if available
if [ -f "outputs/evaluation/evaluation_report.csv" ]; then
    echo ""
    echo "Performance Summary:"
    python -c "
import pandas as pd
import os
if os.path.exists('outputs/evaluation/evaluation_report.csv'):
    df = pd.read_csv('outputs/evaluation/evaluation_report.csv')
    df = df.sort_values('F1 Score', ascending=False)
    print('  Top 3 models by F1 score:')
    for i in range(min(3, len(df))):
        row = df.iloc[i]
        print(f'    {i+1}. {row[\"Model\"]}: F1={row[\"F1 Score\"]:.4f}, Params={row[\"Parameters (M)\"]:.1f}M')
" 2>/dev/null || echo "  Could not load evaluation results"
fi

echo ""
echo "Output Structure:"
echo "=================="
echo "outputs/"
[ -d "outputs/pretrained_models" ] && echo "├── pretrained_models/     # Continued pretrained models"
[ -d "outputs/finetuned_models" ] && echo "├── finetuned_models/      # Fine-tuned NER models"
[ -d "outputs/ensemble" ] && echo "├── ensemble/              # Teacher ensemble configuration"
[ -d "outputs/distilled_model" ] && echo "├── distilled_model/       # Final student model"
[ -d "outputs/evaluation" ] && echo "└── evaluation/            # Evaluation results and reports"

echo ""
echo "Next Steps:"
echo "==========="
echo "1. Review evaluation results in: outputs/evaluation/evaluation_report.md"
if [ -f "outputs/evaluation/model_comparison.png" ]; then
    echo "2. View performance plots: outputs/evaluation/model_comparison.png"
fi
if [ -d "outputs/distilled_model" ]; then
    echo "3. Use the student model for inference:"
    echo "   python inference.py --model_path outputs/distilled_model --interactive"
fi

echo ""
echo "Pipeline artifacts saved in outputs/ directory"
echo "================================================="