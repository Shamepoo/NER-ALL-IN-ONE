#!/bin/bash
# Script to create teacher ensemble from finetuned models

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
FINETUNED_DIR="outputs/finetuned_models"
OUTPUT_DIR="outputs/ensemble"
TEST_DATA_PATH=""

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -f, --finetuned-dir DIR     Finetuned models directory (default: outputs/finetuned_models)"
    echo "  -o, --output-dir DIR        Output directory (default: outputs/ensemble)"
    echo "  -t, --test-data FILE        Test data file for evaluation (optional)"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --finetuned-dir outputs/finetuned_models --test-data data/test.txt"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -f|--finetuned-dir)
            FINETUNED_DIR="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -t|--test-data)
            TEST_DATA_PATH="$2"
            shift 2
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

# Validate required arguments
if [ ! -d "$FINETUNED_DIR" ]; then
    echo "Error: Finetuned models directory does not exist: $FINETUNED_DIR"
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file does not exist: $CONFIG_FILE"
    exit 1
fi

# Check if test data exists (if provided)
if [ -n "$TEST_DATA_PATH" ] && [ ! -f "$TEST_DATA_PATH" ]; then
    echo "Error: Test data file does not exist: $TEST_DATA_PATH"
    exit 1
fi

# Check if finetuned models exist
finetuned_count=$(find "$FINETUNED_DIR" -type d -name "*-ner" | wc -l)
if [ "$finetuned_count" -eq 0 ]; then
    echo "Error: No finetuned models found in $FINETUNED_DIR"
    echo "Run finetuning first: ./scripts/02_finetune_ner.sh"
    exit 1
fi

if [ "$finetuned_count" -lt 2 ]; then
    echo "Warning: Found only $finetuned_count model. Ensemble works best with multiple models."
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "STEP 3: CREATING TEACHER ENSEMBLE"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Finetuned models: $FINETUNED_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Found $finetuned_count finetuned models"
if [ -n "$TEST_DATA_PATH" ]; then
    echo "Test data: $TEST_DATA_PATH"
fi
echo ""

# Check if virtual environment should be activated
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# Check dependencies
echo "Checking dependencies..."
python -c "import torch, transformers, numpy, yaml" 2>/dev/null || {
    echo "Error: Required packages not installed. Run 'pip install -r requirements.txt'"
    exit 1
}

# List available models
echo "Available finetuned models:"
find "$FINETUNED_DIR" -type d -name "*-ner" | while read -r model_dir; do
    model_name=$(basename "$model_dir")
    echo "  - $model_name"
done
echo ""

# Prepare command arguments
ENSEMBLE_ARGS="--finetuned_models_dir $FINETUNED_DIR --output_dir $OUTPUT_DIR --config $CONFIG_FILE"

if [ -n "$TEST_DATA_PATH" ]; then
    ENSEMBLE_ARGS="$ENSEMBLE_ARGS --test_data_path $TEST_DATA_PATH"
fi

# Run ensemble creation
echo "Creating teacher ensemble..."
python ensemble/ensemble_models.py $ENSEMBLE_ARGS

# Check if ensemble creation was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "ENSEMBLE CREATION COMPLETED!"
    echo "========================================="
    echo "Ensemble configuration saved in: $OUTPUT_DIR"
    
    # Show ensemble configuration
    CONFIG_PATH="$OUTPUT_DIR/ensemble_config.yaml"
    if [ -f "$CONFIG_PATH" ]; then
        echo ""
        echo "Ensemble configuration:"
        echo "  Config file: $CONFIG_PATH"
        echo "  Voting strategy: $(grep 'voting_strategy:' $CONFIG_PATH | cut -d' ' -f2)"
        echo "  Temperature: $(grep 'temperature:' $CONFIG_PATH | cut -d' ' -f2)"
        echo "  Models in ensemble: $(grep -A 10 'models:' $CONFIG_PATH | grep '  .*:' | wc -l)"
    fi
    
    # Show evaluation results if test data was provided
    EVAL_PATH="$OUTPUT_DIR/ensemble_evaluation.json"
    if [ -f "$EVAL_PATH" ]; then
        echo ""
        echo "Ensemble evaluation results:"
        python -c "
import json
with open('$EVAL_PATH', 'r') as f:
    metrics = json.load(f)
print(f'  Precision: {metrics[\"precision\"]:.4f}')
print(f'  Recall: {metrics[\"recall\"]:.4f}')
print(f'  F1 Score: {metrics[\"f1\"]:.4f}')
"
    fi
    
    echo ""
    echo "Next step: Run knowledge distillation with:"
    echo "  ./scripts/04_knowledge_distillation.sh --ensemble-config $CONFIG_PATH"
else
    echo ""
    echo "========================================="
    echo "ENSEMBLE CREATION FAILED!"
    echo "========================================="
    echo "Check the logs above for error details."
    exit 1
fi