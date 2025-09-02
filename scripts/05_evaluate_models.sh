#!/bin/bash
# Script to evaluate and compare all models

set -e  # Exit on any error

# Default values
CONFIG_FILE="configs/config.yaml"
TEST_DATA_PATH=""
FINETUNED_DIR="outputs/finetuned_models"
STUDENT_MODEL="outputs/distilled_model"
OUTPUT_DIR="outputs/evaluation"
SINGLE_MODEL=""

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  -c, --config FILE           Configuration file (default: configs/config.yaml)"
    echo "  -t, --test-data FILE        Test data file (required)"
    echo "  -f, --finetuned-dir DIR     Finetuned models directory (default: outputs/finetuned_models)"
    echo "  -s, --student-model DIR     Student model directory (default: outputs/distilled_model)"
    echo "  -o, --output-dir DIR        Output directory (default: outputs/evaluation)"
    echo "  -m, --single-model DIR      Evaluate only a single model"
    echo "  --benchmark                 Run inference speed benchmark"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --test-data data/test.txt                    # Evaluate all models"
    echo "  $0 --test-data data/test.txt --single-model outputs/distilled_model"
    echo "  $0 --test-data data/test.txt --benchmark       # Include speed benchmark"
    exit 1
}

BENCHMARK_MODE=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -t|--test-data)
            TEST_DATA_PATH="$2"
            shift 2
            ;;
        -f|--finetuned-dir)
            FINETUNED_DIR="$2"
            shift 2
            ;;
        -s|--student-model)
            STUDENT_MODEL="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -m|--single-model)
            SINGLE_MODEL="$2"
            shift 2
            ;;
        --benchmark)
            BENCHMARK_MODE=true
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

# Validate required arguments
if [ -z "$TEST_DATA_PATH" ]; then
    echo "Error: Test data file is required"
    show_usage
fi

if [ ! -f "$TEST_DATA_PATH" ]; then
    echo "Error: Test data file does not exist: $TEST_DATA_PATH"
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file does not exist: $CONFIG_FILE"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "STEP 5: MODEL EVALUATION"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Test data: $TEST_DATA_PATH"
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

# Check dependencies
echo "Checking dependencies..."
python -c "import torch, transformers, seqeval, matplotlib, pandas" 2>/dev/null || {
    echo "Error: Required packages not installed. Run 'pip install -r requirements.txt'"
    exit 1
}

# Single model evaluation
if [ -n "$SINGLE_MODEL" ]; then
    if [ ! -d "$SINGLE_MODEL" ]; then
        echo "Error: Single model directory does not exist: $SINGLE_MODEL"
        exit 1
    fi
    
    echo "Evaluating single model: $SINGLE_MODEL"
    echo ""
    
    python evaluation/evaluate_models.py \
        --model_path "$SINGLE_MODEL" \
        --test_data_path "$TEST_DATA_PATH" \
        --output_dir "$OUTPUT_DIR" \
        --config "$CONFIG_FILE"
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "Single model evaluation completed!"
        echo "Results saved in: $OUTPUT_DIR/single_model_results.json"
        
        # Show results
        if [ -f "$OUTPUT_DIR/single_model_results.json" ]; then
            echo ""
            echo "Evaluation Results:"
            python -c "
import json
with open('$OUTPUT_DIR/single_model_results.json', 'r') as f:
    results = json.load(f)
print(f'  Precision: {results[\"precision\"]:.4f}')
print(f'  Recall: {results[\"recall\"]:.4f}')
print(f'  F1 Score: {results[\"f1\"]:.4f}')
print(f'  Parameters: {results[\"model_parameters\"]:,} ({results[\"model_parameters\"]/1e6:.1f}M)')
print(f'  Avg inference time: {results[\"avg_time_per_sample\"]:.4f}s')
"
        fi
    fi
    exit 0
fi

# Multi-model comparison
echo "Preparing models for comparison..."

# Create models configuration JSON
MODELS_CONFIG="$OUTPUT_DIR/models_config.json"
echo "{" > "$MODELS_CONFIG"

model_count=0

# Add finetuned models
if [ -d "$FINETUNED_DIR" ]; then
    echo "Found finetuned models directory: $FINETUNED_DIR"
    find "$FINETUNED_DIR" -type d -name "*-ner" | while read -r model_dir; do
        model_name=$(basename "$model_dir" | sed 's/-ner$//')
        echo "  Found finetuned model: $model_name"
    done
    
    # Add to JSON (this is a simplified approach)
    python -c "
import json
import os
models = {}
finetuned_dir = '$FINETUNED_DIR'
if os.path.exists(finetuned_dir):
    for item in os.listdir(finetuned_dir):
        model_path = os.path.join(finetuned_dir, item)
        if os.path.isdir(model_path) and item.endswith('-ner'):
            model_name = item.replace('-ner', '').replace('-', '_') + '_finetuned'
            models[model_name] = model_path

# Add student model
student_model = '$STUDENT_MODEL'
if os.path.exists(student_model):
    models['distilled_student'] = student_model

with open('$MODELS_CONFIG', 'w') as f:
    json.dump(models, f, indent=2)
    
print(f'Created models configuration with {len(models)} models')
for name, path in models.items():
    print(f'  {name}: {path}')
"
    
    model_count=$(python -c "
import json
with open('$MODELS_CONFIG', 'r') as f:
    models = json.load(f)
print(len(models))
")
fi

if [ "$model_count" -eq 0 ]; then
    echo "Error: No models found for evaluation"
    echo "Make sure you have run the previous steps:"
    echo "  - Finetuning: ./scripts/02_finetune_ner.sh"
    echo "  - Distillation: ./scripts/04_knowledge_distillation.sh"
    exit 1
fi

echo ""
echo "Evaluating $model_count models..."
echo ""

# Run evaluation
python evaluation/evaluate_models.py \
    --models_config "$MODELS_CONFIG" \
    --test_data_path "$TEST_DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --config "$CONFIG_FILE"

# Check if evaluation was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "EVALUATION COMPLETED SUCCESSFULLY!"
    echo "========================================="
    echo "Results saved in: $OUTPUT_DIR"
    echo ""
    
    # Show summary
    echo "Generated files:"
    [ -f "$OUTPUT_DIR/comparison_results.json" ] && echo "  - comparison_results.json (Raw results)"
    [ -f "$OUTPUT_DIR/evaluation_report.csv" ] && echo "  - evaluation_report.csv (Tabular summary)"
    [ -f "$OUTPUT_DIR/evaluation_report.md" ] && echo "  - evaluation_report.md (Detailed report)"
    [ -f "$OUTPUT_DIR/model_comparison.png" ] && echo "  - model_comparison.png (Visualization)"
    
    # Show best performing model
    if [ -f "$OUTPUT_DIR/evaluation_report.csv" ]; then
        echo ""
        echo "Best performing model:"
        python -c "
import pandas as pd
df = pd.read_csv('$OUTPUT_DIR/evaluation_report.csv')
df = df.sort_values('F1 Score', ascending=False)
best = df.iloc[0]
print(f'  Model: {best[\"Model\"]}')
print(f'  F1 Score: {best[\"F1 Score\"]:.4f}')
print(f'  Parameters: {best[\"Parameters (M)\"]:.1f}M')
print(f'  Inference Time: {best[\"Avg Inference Time (s)\"]:.4f}s')
"
    fi
    
    # Show efficiency analysis
    if [ -f "$OUTPUT_DIR/comparison_results.json" ]; then
        echo ""
        echo "Efficiency analysis (F1/Parameters ratio):"
        python -c "
import json
with open('$OUTPUT_DIR/comparison_results.json', 'r') as f:
    results = json.load(f)

efficiency = []
for model, metrics in results.items():
    f1 = metrics['f1']
    params = metrics['model_parameters'] / 1e6  # in millions
    eff = f1 / params
    efficiency.append((model, eff, f1, params))

efficiency.sort(key=lambda x: x[1], reverse=True)
print('  Most efficient models:')
for i, (model, eff, f1, params) in enumerate(efficiency[:3]):
    print(f'    {i+1}. {model}: {eff:.6f} (F1: {f1:.4f}, {params:.1f}M params)')
"
    fi
    
    echo ""
    echo "View the detailed report at: $OUTPUT_DIR/evaluation_report.md"
    
    if [ -f "$OUTPUT_DIR/model_comparison.png" ]; then
        echo "View comparison plots at: $OUTPUT_DIR/model_comparison.png"
    fi
    
else
    echo ""
    echo "========================================="
    echo "EVALUATION FAILED!"
    echo "========================================="
    echo "Check the logs above for error details."
    exit 1
fi

# Run benchmark if requested
if [ "$BENCHMARK_MODE" = true ]; then
    echo ""
    echo "Running inference speed benchmark..."
    
    # Create sample texts for benchmarking
    SAMPLE_TEXTS_FILE="$OUTPUT_DIR/benchmark_texts.txt"
    cat > "$SAMPLE_TEXTS_FILE" << 'EOF'
The patient was diagnosed with diabetes mellitus type 2.
Treatment with metformin was initiated at 500mg twice daily.
Patient reported symptoms of fatigue and increased thirst.
Blood pressure medication lisinopril was added to the regimen.
The patient showed improvement after two weeks of treatment.
EOF
    
    echo "Benchmarking with sample medical texts..."
    python -c "
import json
import time
from transformers import pipeline
import os

# Load models config
with open('$MODELS_CONFIG', 'r') as f:
    models = json.load(f)

# Load sample texts
with open('$SAMPLE_TEXTS_FILE', 'r') as f:
    sample_texts = [line.strip() for line in f if line.strip()]

print('Benchmarking inference speed on', len(sample_texts), 'texts...')
benchmark_results = {}

for model_name, model_path in models.items():
    try:
        print(f'Benchmarking {model_name}...')
        ner_pipeline = pipeline('ner', model=model_path, tokenizer=model_path)
        
        times = []
        for _ in range(3):  # 3 runs
            start_time = time.time()
            for text in sample_texts:
                _ = ner_pipeline(text)
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = sum(times) / len(times)
        avg_per_text = avg_time / len(sample_texts)
        
        benchmark_results[model_name] = {
            'total_time': avg_time,
            'time_per_text': avg_per_text,
            'texts_per_second': 1.0 / avg_per_text
        }
        
        print(f'  Avg time per text: {avg_per_text:.4f}s ({1.0/avg_per_text:.1f} texts/sec)')
        
    except Exception as e:
        print(f'  Error benchmarking {model_name}: {e}')

# Save benchmark results
with open('$OUTPUT_DIR/benchmark_results.json', 'w') as f:
    json.dump(benchmark_results, f, indent=2)

print('')
print('Speed ranking (fastest to slowest):')
speed_ranking = sorted(benchmark_results.items(), key=lambda x: x[1]['time_per_text'])
for i, (model, metrics) in enumerate(speed_ranking):
    print(f'  {i+1}. {model}: {metrics[\"time_per_text\"]:.4f}s/text ({metrics[\"texts_per_second\"]:.1f} texts/sec)')
"
    
    echo "Benchmark results saved in: $OUTPUT_DIR/benchmark_results.json"
fi

echo ""
echo "========================================="
echo "MEDICAL NER PIPELINE COMPLETED!"
echo "========================================="
echo "All results available in: $OUTPUT_DIR"