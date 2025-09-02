#!/bin/bash
# Script to finetune pretrained models on medical NER data

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
PRETRAINED_DIR="outputs/pretrained_models"
NER_DATA_PATH=""
OUTPUT_DIR="outputs/finetuned_models"

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -p, --pretrained-dir DIR    Pretrained models directory (default: outputs/pretrained_models)"
    echo "  -d, --ner-data FILE         NER training data file (required)"
    echo "  -o, --output-dir DIR        Output directory (default: outputs/finetuned_models)"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --ner-data data/annotated_ner/train.txt"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -p|--pretrained-dir)
            PRETRAINED_DIR="$2"
            shift 2
            ;;
        -d|--ner-data)
            NER_DATA_PATH="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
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
if [ -z "$NER_DATA_PATH" ]; then
    echo "Error: NER data file is required"
    show_usage
fi

if [ ! -f "$NER_DATA_PATH" ]; then
    echo "Error: NER data file does not exist: $NER_DATA_PATH"
    exit 1
fi

if [ ! -d "$PRETRAINED_DIR" ]; then
    echo "Error: Pretrained models directory does not exist: $PRETRAINED_DIR"
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file does not exist: $CONFIG_FILE"
    exit 1
fi

# Check if pretrained models exist
pretrained_count=$(find "$PRETRAINED_DIR" -type d -name "*-medical" | wc -l)
if [ "$pretrained_count" -eq 0 ]; then
    echo "Error: No pretrained models found in $PRETRAINED_DIR"
    echo "Run pretraining first: ./scripts/01_pretrain_models.sh"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "STEP 2: FINETUNING NER MODELS"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Pretrained models: $PRETRAINED_DIR"
echo "NER data: $NER_DATA_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "Found $pretrained_count pretrained models"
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
python -c "import torch, transformers, datasets, seqeval" 2>/dev/null || {
    echo "Error: Required packages not installed. Run 'pip install -r requirements.txt'"
    exit 1
}

# Validate NER data format
echo "Validating NER data format..."
head -20 "$NER_DATA_PATH" | python -c "
import sys
lines = sys.stdin.readlines()
valid = True
for line in lines:
    line = line.strip()
    if line and '\t' not in line:
        print(f'Error: Invalid format in line: {line}')
        print('Expected format: TOKEN<TAB>LABEL')
        valid = False
        break
if valid:
    print('NER data format is valid')
else:
    exit(1)
" || exit 1

# Run finetuning
echo "Starting finetuning process..."
python finetune/finetune_ner.py \
    --pretrained_models_dir "$PRETRAINED_DIR" \
    --ner_data_path "$NER_DATA_PATH" \
    --config "$CONFIG_FILE"

# Check if finetuning was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "FINETUNING COMPLETED SUCCESSFULLY!"
    echo "========================================="
    echo "Finetuned models saved in: $OUTPUT_DIR"
    
    # List created models
    echo ""
    echo "Created models:"
    find "$OUTPUT_DIR" -type d -name "*-ner" | while read -r model_dir; do
        model_name=$(basename "$model_dir")
        model_size=$(du -sh "$model_dir" | cut -f1)
        echo "  - $model_name (Size: $model_size)"
    done
    
    echo ""
    echo "Next step: Run ensemble creation with:"
    echo "  ./scripts/03_create_ensemble.sh --finetuned-dir $OUTPUT_DIR"
else
    echo ""
    echo "========================================="
    echo "FINETUNING FAILED!"
    echo "========================================="
    echo "Check the logs above for error details."
    exit 1
fi