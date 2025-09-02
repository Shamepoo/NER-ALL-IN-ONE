# Medical Named Entity Recognition (NER) Pipeline

A comprehensive pipeline for developing high-performance medical NER models using ensemble learning and knowledge distillation.

## Overview

This project implements a three-stage approach to medical NER:

1. **Continued Pretraining**: Multiple BERT-like models are continued pretrained on medical text corpora
2. **Fine-tuning**: Models are fine-tuned on annotated medical NER datasets  
3. **Ensemble + Distillation**: Fine-tuned models form an ensemble teacher that distills knowledge into a compact student model

## Project Structure

```
NER/
├── configs/
│   └── config.yaml              # Main configuration file
├── data/                        # Data directories (create as needed)
├── pretrain/
│   └── pretrain_models.py       # Continued pretraining implementation
├── finetune/
│   └── finetune_ner.py          # Model fine-tuning for NER
├── ensemble/
│   └── ensemble_models.py       # Ensemble teacher implementation
├── distillation/
│   └── knowledge_distillation.py # Knowledge distillation pipeline
├── evaluation/
│   └── evaluate_models.py       # Model evaluation and comparison
├── utils/
│   └── data_utils.py            # Data processing utilities
├── run_pipeline.py              # Complete pipeline orchestrator
├── inference.py                 # Inference script for trained models
└── requirements.txt             # Python dependencies
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your data directories:
```bash
mkdir -p data/medical_corpus data/annotated_ner
```

## Usage

### Complete Pipeline

Run the entire pipeline with:

```bash
python run_pipeline.py \
    --medical_corpus_dir data/medical_corpus \
    --ner_data_path data/annotated_ner/train.txt \
    --test_data_path data/annotated_ner/test.txt
```

### Individual Steps

You can also run individual steps:

#### 1. Pretrain Models
```bash
python pretrain/pretrain_models.py \
    --medical_corpus_dir data/medical_corpus
```

#### 2. Fine-tune Models
```bash
python finetune/finetune_ner.py \
    --pretrained_models_dir outputs/pretrained_models \
    --ner_data_path data/annotated_ner/train.txt
```

#### 3. Create Ensemble
```bash
python ensemble/ensemble_models.py \
    --finetuned_models_dir outputs/finetuned_models \
    --test_data_path data/annotated_ner/test.txt
```

#### 4. Knowledge Distillation
```bash
python distillation/knowledge_distillation.py \
    --ensemble_config_path outputs/ensemble/ensemble_config.yaml \
    --ner_data_path data/annotated_ner/train.txt \
    --output_dir outputs/distilled_model
```

#### 5. Evaluation
```bash
python evaluation/evaluate_models.py \
    --models_config model_paths.json \
    --test_data_path data/annotated_ner/test.txt \
    --output_dir outputs/evaluation
```

### Inference

Use trained models for inference:

```bash
# Interactive mode
python inference.py --model_path outputs/distilled_model --interactive

# Single text
python inference.py --model_path outputs/distilled_model --text "Patient has diabetes and hypertension."

# Batch processing
python inference.py --model_path outputs/distilled_model --input_file texts.txt --output_file results.json
```

## Data Format

### Medical Corpus (Pretraining)
- Plain text files (.txt) in the medical corpus directory
- One document per file or one sentence per line

### NER Data (Training/Testing)
CoNLL format with token and label per line:
```
Patient	O
has	O
diabetes	B-DISEASE
and	O
hypertension	B-DISEASE
.	O

The	O
medication	O
metformin	B-DRUG
was	O
prescribed	O
.	O
```

## Configuration

Edit `configs/config.yaml` to customize:

- **Base models**: BERT-like models to pretrain
- **Student model**: Compact model for distillation
- **Training parameters**: Learning rates, batch sizes, epochs
- **NER labels**: Entity types to recognize
- **Data paths**: Input/output directories

### Default NER Labels

- `O`: Outside entity
- `B-DISEASE`, `I-DISEASE`: Disease entities
- `B-DRUG`, `I-DRUG`: Drug/medication entities  
- `B-SYMPTOM`, `I-SYMPTOM`: Symptom entities
- `B-TREATMENT`, `I-TREATMENT`: Treatment entities

## Model Architecture

### Teacher Ensemble
- Multiple fine-tuned BERT-like models (BERT, RoBERTa, ALBERT, DistilBERT)
- Soft voting with temperature scaling
- Generates soft labels for knowledge distillation

### Student Model
- Lightweight DistilBERT model
- Trained with combined loss:
  - Cross-entropy with ground truth labels (α)
  - KL divergence with teacher predictions (1-α)

## Output Structure

The pipeline creates the following output structure:

```
outputs/
├── pretrained_models/           # Continued pretrained models
├── finetuned_models/           # Fine-tuned NER models
├── ensemble/                   # Ensemble configuration
├── distilled_model/            # Final student model
└── evaluation/                 # Evaluation results and plots
    ├── model_comparison.png    # Performance comparison plots
    ├── evaluation_report.csv   # Detailed metrics
    └── evaluation_report.md    # Comprehensive report
```

## Performance Monitoring

The pipeline provides comprehensive evaluation including:

- **Standard NER metrics**: Precision, Recall, F1-score
- **Efficiency metrics**: Model size, inference speed
- **Comparative analysis**: Teacher vs student performance
- **Visual reports**: Performance plots and detailed analysis

## Hardware Requirements

- **GPU recommended**: For faster training (CUDA compatible)
- **RAM**: 8GB+ recommended for larger models
- **Storage**: Varies by corpus size and number of models

## Contributing

1. Follow the existing code structure and naming conventions
2. Add appropriate logging and error handling
3. Update documentation for new features
4. Test with small datasets before full runs

## License

This project is intended for research and educational purposes in medical NLP.