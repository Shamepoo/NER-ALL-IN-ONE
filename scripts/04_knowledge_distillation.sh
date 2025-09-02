#!/bin/bash
# Script to perform knowledge distillation from teacher ensemble to student model

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
ENSEMBLE_CONFIG="outputs/ensemble/ensemble_config.yaml"
NER_DATA_PATH=""
OUTPUT_DIR="outputs/distilled_model"
TEST_DATA_PATH=""

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -e, --ensemble-config FILE  Ensemble configuration file (default: outputs/ensemble/ensemble_config.yaml)"
    echo "  -d, --ner-data FILE         NER training data file (required)"
    echo "  -o, --output-dir DIR        Output directory (default: outputs/distilled_model)"
    echo "  -t, --test-data FILE        Test data file for comparison (optional)"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --ner-data data/train.txt --test-data data/test.txt"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -e|--ensemble-config)
            ENSEMBLE_CONFIG="$2"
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
if [ -z "$NER_DATA_PATH" ]; then
    echo "Error: NER data file is required"
    show_usage
fi

if [ ! -f "$NER_DATA_PATH" ]; then
    echo "Error: NER data file does not exist: $NER_DATA_PATH"
    exit 1
fi

if [ ! -f "$ENSEMBLE_CONFIG" ]; then
    echo "Error: Ensemble configuration file does not exist: $ENSEMBLE_CONFIG"
    echo "Run ensemble creation first: ./scripts/03_create_ensemble.sh"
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

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "STEP 4: KNOWLEDGE DISTILLATION"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Ensemble config: $ENSEMBLE_CONFIG"
echo "NER training data: $NER_DATA_PATH"
echo "Output directory: $OUTPUT_DIR"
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
python -c "import torch, transformers, datasets, numpy" 2>/dev/null || {
    echo "Error: Required packages not installed. Run 'pip install -r requirements.txt'"
    exit 1
}

# Show distillation configuration
echo "Distillation configuration:"
python -c "
import yaml
with open('$CONFIG_FILE', 'r') as f:
    config = yaml.safe_load(f)
distill_config = config['distillation']
print(f'  Student model: {config[\"models\"][\"student_model\"]}')
print(f'  Temperature: {distill_config[\"temperature\"]}')
print(f'  Alpha (hard loss weight): {distill_config[\"alpha\"]}')
print(f'  Batch size: {distill_config[\"batch_size\"]}')
print(f'  Learning rate: {distill_config[\"learning_rate\"]}')
print(f'  Epochs: {distill_config[\"epochs\"]}')
"
echo ""

# Show ensemble information
echo "Teacher ensemble information:"
python -c "
import yaml
with open('$ENSEMBLE_CONFIG', 'r') as f:
    config = yaml.safe_load(f)
models = config['models']
print(f'  Number of teacher models: {len(models)}')
print(f'  Voting strategy: {config[\"voting_strategy\"]}')
print(f'  Temperature: {config[\"temperature\"]}')
print('  Teacher models:')
for model_name in models:
    print(f'    - {model_name}')
"
echo ""

# Prepare command arguments
DISTILL_ARGS="--ensemble_config_path $ENSEMBLE_CONFIG --ner_data_path $NER_DATA_PATH --output_dir $OUTPUT_DIR --config $CONFIG_FILE"

if [ -n "$TEST_DATA_PATH" ]; then
    DISTILL_ARGS="$DISTILL_ARGS --test_data_path $TEST_DATA_PATH"
fi

# Run knowledge distillation
echo "Starting knowledge distillation..."
echo "This may take a while depending on data size and number of epochs..."
echo ""

python distillation/knowledge_distillation.py $DISTILL_ARGS

# Check if distillation was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "KNOWLEDGE DISTILLATION COMPLETED!"
    echo "========================================="
    echo "Student model saved in: $OUTPUT_DIR"
    
    # Show model information
    if [ -d "$OUTPUT_DIR" ]; then
        model_size=$(du -sh "$OUTPUT_DIR" | cut -f1)
        echo ""
        echo "Student model information:"
        echo "  Model directory: $OUTPUT_DIR"
        echo "  Model size: $model_size"
        
        # Show parameter count if possible
        python -c "
try:
    from transformers import AutoModelForTokenClassification
    model = AutoModelForTokenClassification.from_pretrained('$OUTPUT_DIR')
    param_count = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {param_count:,} ({param_count/1e6:.1f}M)')
except Exception as e:
    print(f'  Could not load model to count parameters: {e}')
" 2>/dev/null || echo "  Could not determine parameter count"
    fi
    
    # Show comparison results if available
    COMPARISON_PATH="$OUTPUT_DIR/model_comparison.json"
    if [ -f "$COMPARISON_PATH" ]; then
        echo ""
        echo "Teacher vs Student comparison:"
        python -c "
import json
with open('$COMPARISON_PATH', 'r') as f:
    comp = json.load(f)
teacher = comp['teacher_metrics']
student = comp['student_metrics']
retention = comp['performance_retention']
print(f'  Teacher F1: {teacher[\"f1\"]:.4f}')
print(f'  Student F1: {student[\"f1\"]:.4f}')
print(f'  F1 retention: {retention[\"f1_ratio\"]:.4f} ({retention[\"f1_ratio\"]*100:.1f}%)')
print(f'  Precision retention: {retention[\"precision_ratio\"]:.4f} ({retention[\"precision_ratio\"]*100:.1f}%)')
print(f'  Recall retention: {retention[\"recall_ratio\"]:.4f} ({retention[\"recall_ratio\"]*100:.1f}%)')
"
    fi
    
    echo ""
    echo "Next step: Run evaluation with:"
    echo "  ./scripts/05_evaluate_models.sh --student-model $OUTPUT_DIR"
    echo ""
    echo "Or use the model for inference with:"
    echo "  python inference.py --model_path $OUTPUT_DIR --interactive"
else
    echo ""
    echo "========================================="
    echo "KNOWLEDGE DISTILLATION FAILED!"
    echo "========================================="
    echo "Check the logs above for error details."
    exit 1
fi