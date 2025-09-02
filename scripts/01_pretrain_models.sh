#!/bin/bash
# Script to pretrain multiple BERT-like models on medical data

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
MEDICAL_CORPUS_DIR=""
OUTPUT_DIR="outputs/pretrained_models"

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -d, --data-dir DIR          Medical corpus directory (required)"
    echo "  -o, --output-dir DIR        Output directory (default: outputs/pretrained_models)"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --data-dir data/medical_corpus"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -d|--data-dir)
            MEDICAL_CORPUS_DIR="$2"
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
if [ -z "$MEDICAL_CORPUS_DIR" ]; then
    echo "Error: Medical corpus directory is required"
    show_usage
fi

if [ ! -d "$MEDICAL_CORPUS_DIR" ]; then
    echo "Error: Medical corpus directory does not exist: $MEDICAL_CORPUS_DIR"
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file does not exist: $CONFIG_FILE"
    exit 1
fi

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "STEP 1: PRETRAINING BERT-LIKE MODELS"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Medical corpus: $MEDICAL_CORPUS_DIR"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Check if virtual environment should be activated
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# Check if required packages are installed
echo "Checking dependencies..."
python -c "import torch, transformers, datasets" 2>/dev/null || {
    echo "Error: Required packages not installed. Run 'pip install -r requirements.txt'"
    exit 1
}

# Run pretraining
echo "Starting pretraining process..."
python pretrain/pretrain_models.py \
    --medical_corpus_dir "$MEDICAL_CORPUS_DIR" \
    --config "$CONFIG_FILE"

# Check if pretraining was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "PRETRAINING COMPLETED SUCCESSFULLY!"
    echo "========================================="
    echo "Pretrained models saved in: $OUTPUT_DIR"
    
    # List created models
    echo ""
    echo "Created models:"
    find "$OUTPUT_DIR" -type d -name "*-medical" | while read -r model_dir; do
        model_name=$(basename "$model_dir")
        model_size=$(du -sh "$model_dir" | cut -f1)
        echo "  - $model_name (Size: $model_size)"
    done
    
    echo ""
    echo "Next step: Run fine-tuning with:"
    echo "  ./scripts/02_finetune_ner.sh --pretrained-dir $OUTPUT_DIR --ner-data your_ner_data.txt"
else
    echo ""
    echo "========================================="
    echo "PRETRAINING FAILED!"
    echo "========================================="
    echo "Check the logs above for error details."
    exit 1
fi