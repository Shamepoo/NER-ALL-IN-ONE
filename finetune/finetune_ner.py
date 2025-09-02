import torch
import yaml
import numpy as np
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer,
    DataCollatorForTokenClassification
)
from datasets import DatasetDict
import os
import logging
from typing import Dict, List, Tuple
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
import sys
sys.path.append('..')
from utils.data_utils import MedicalDataProcessor, create_label_mappings, split_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalNERFinetuner:
    """Class for finetuning pretrained models on medical NER tasks."""
    
    def __init__(self, config_path: str = "../configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_id, self.id_to_label = create_label_mappings(self.config['labels'])
        logger.info(f"Using device: {self.device}")
        logger.info(f"NER Labels: {self.config['labels']}")
        
    def compute_metrics(self, eval_pred):
        """Compute metrics for NER evaluation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        # Remove ignored index (special tokens)
        true_predictions = [
            [self.id_to_label[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.id_to_label[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        results = {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
        }
        
        return results
    
    def finetune_model(self, model_path: str, train_dataset: DatasetDict, 
                      output_dir: str, model_name: str) -> str:
        """
        Finetune a single pretrained model on NER data.
        
        Args:
            model_path: Path to the pretrained model
            train_dataset: Training/validation datasets
            output_dir: Directory to save the finetuned model
            model_name: Name identifier for the model
            
        Returns:
            Path to the saved finetuned model
        """
        logger.info(f"Starting finetuning for {model_name}")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(
            model_path,
            num_labels=len(self.config['labels']),
            id2label=self.id_to_label,
            label2id=self.label_to_id,
        )
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        )
        
        # Training arguments
        model_output_dir = os.path.join(output_dir, f"{model_name}-ner")
        training_args = TrainingArguments(
            output_dir=model_output_dir,
            num_train_epochs=self.config['finetune']['epochs'],
            per_device_train_batch_size=self.config['finetune']['batch_size'],
            per_device_eval_batch_size=self.config['finetune']['batch_size'],
            warmup_ratio=self.config['finetune']['warmup_ratio'],
            weight_decay=self.config['finetune']['weight_decay'],
            learning_rate=self.config['finetune']['learning_rate'],
            logging_dir=f"{model_output_dir}/logs",
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset['train'],
            eval_dataset=train_dataset['validation'],
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # Train the model
        logger.info("Starting finetuning...")
        trainer.train()
        
        # Evaluate on test set
        if 'test' in train_dataset:
            test_results = trainer.evaluate(train_dataset['test'])
            logger.info(f"Test results for {model_name}: {test_results}")
        
        # Save the final model
        trainer.save_model()
        tokenizer.save_pretrained(model_output_dir)
        
        logger.info(f"Finetuning completed. Model saved to {model_output_dir}")
        return model_output_dir
    
    def finetune_all_models(self, pretrained_models: Dict[str, str], 
                           ner_data_path: str) -> Dict[str, str]:
        """
        Finetune all pretrained models on NER data.
        
        Args:
            pretrained_models: Dictionary mapping model names to their paths
            ner_data_path: Path to NER training data
            
        Returns:
            Dictionary mapping model names to their finetuned paths
        """
        # Load and prepare NER data
        data_processor = MedicalDataProcessor("bert-base-uncased")  # Temp for data loading
        ner_data = data_processor.load_ner_data(ner_data_path)
        
        if not ner_data['sentences']:
            logger.error("No NER data found")
            return {}
        
        # Create output directory
        output_dir = os.path.join(self.config['data']['output_dir'], 'finetuned_models')
        os.makedirs(output_dir, exist_ok=True)
        
        finetuned_models = {}
        
        # Finetune each pretrained model
        for original_model_name, pretrained_path in pretrained_models.items():
            try:
                # Prepare data with correct tokenizer for this model
                tokenizer_name = pretrained_path
                data_processor_model = MedicalDataProcessor(
                    tokenizer_name=tokenizer_name,
                    max_length=self.config['finetune']['max_length']
                )
                
                # Prepare NER dataset
                ner_dataset = data_processor_model.prepare_ner_dataset(
                    ner_data['sentences'],
                    ner_data['labels'],
                    self.label_to_id
                )
                
                # Split dataset
                dataset_splits = split_dataset(ner_dataset)
                
                # Generate model name
                model_name = original_model_name.replace('/', '-')
                
                # Finetune model
                finetuned_path = self.finetune_model(
                    pretrained_path,
                    dataset_splits,
                    output_dir,
                    model_name
                )
                
                finetuned_models[original_model_name] = finetuned_path
                logger.info(f"Successfully finetuned {original_model_name}")
                
            except Exception as e:
                logger.error(f"Failed to finetune {original_model_name}: {str(e)}")
        
        return finetuned_models
    
    def evaluate_model(self, model_path: str, test_data_path: str) -> Dict:
        """Evaluate a single finetuned model."""
        logger.info(f"Evaluating model at {model_path}")
        
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        
        # Prepare test data
        data_processor = MedicalDataProcessor(model_path)
        test_data = data_processor.load_ner_data(test_data_path)
        test_dataset = data_processor.prepare_ner_dataset(
            test_data['sentences'],
            test_data['labels'],
            self.label_to_id
        )
        
        # Create trainer for evaluation
        trainer = Trainer(
            model=model,
            tokenizer=tokenizer,
            compute_metrics=self.compute_metrics,
        )
        
        # Evaluate
        results = trainer.evaluate(test_dataset)
        logger.info(f"Evaluation results: {results}")
        
        return results

def main():
    """Main function to run finetuning."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Finetune models on medical NER data")
    parser.add_argument("--pretrained_models_dir", type=str, required=True,
                       help="Directory containing pretrained models")
    parser.add_argument("--ner_data_path", type=str, required=True,
                       help="Path to NER training data")
    parser.add_argument("--config", type=str, default="../configs/config.yaml",
                       help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Initialize finetuner
    finetuner = MedicalNERFinetuner(args.config)
    
    # Load pretrained models paths
    pretrained_models = {}
    for model_dir in os.listdir(args.pretrained_models_dir):
        model_path = os.path.join(args.pretrained_models_dir, model_dir)
        if os.path.isdir(model_path):
            # Extract original model name from directory name
            original_name = model_dir.replace('-medical', '').replace('-', '/')
            pretrained_models[original_name] = model_path
    
    # Finetune all models
    finetuned_models = finetuner.finetune_all_models(pretrained_models, args.ner_data_path)
    
    logger.info("Finetuning completed for all models:")
    for model_name, path in finetuned_models.items():
        logger.info(f"  {model_name}: {path}")

if __name__ == "__main__":
    main()