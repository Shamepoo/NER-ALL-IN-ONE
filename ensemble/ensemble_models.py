import torch
import torch.nn as nn
import yaml
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification
from typing import Dict, List, Tuple, Optional
import os
import logging
from collections import defaultdict
import sys
sys.path.append('..')
from utils.data_utils import MedicalDataProcessor, create_label_mappings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalNERTeacherEnsemble:
    """Ensemble of finetuned NER models to serve as teacher for knowledge distillation."""
    
    def __init__(self, config_path: str = "../configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_id, self.id_to_label = create_label_mappings(self.config['labels'])
        self.models = {}
        self.tokenizers = {}
        self.voting_strategy = self.config['ensemble']['voting_strategy']
        self.temperature = self.config['ensemble']['temperature']
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Ensemble voting strategy: {self.voting_strategy}")
    
    def load_models(self, finetuned_models: Dict[str, str]) -> None:
        """
        Load all finetuned models for ensemble.
        
        Args:
            finetuned_models: Dictionary mapping model names to their paths
        """
        logger.info("Loading finetuned models for ensemble...")
        
        for model_name, model_path in finetuned_models.items():
            try:
                # Load tokenizer and model
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForTokenClassification.from_pretrained(model_path)
                model.to(self.device)
                model.eval()
                
                self.tokenizers[model_name] = tokenizer
                self.models[model_name] = model
                
                logger.info(f"Loaded {model_name} from {model_path}")
                
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {str(e)}")
        
        logger.info(f"Ensemble loaded {len(self.models)} models")
    
    def tokenize_inputs(self, texts: List[str], model_name: str) -> Dict:
        """Tokenize inputs for a specific model."""
        tokenizer = self.tokenizers[model_name]
        
        # Handle both regular strings and pre-tokenized inputs
        if isinstance(texts[0], list):
            # Pre-tokenized
            inputs = tokenizer(
                texts,
                truncation=True,
                padding=True,
                is_split_into_words=True,
                return_tensors="pt"
            )
        else:
            # Regular strings
            inputs = tokenizer(
                texts,
                truncation=True,
                padding=True,
                return_tensors="pt"
            )
        
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def predict_single_model(self, texts: List[str], model_name: str) -> torch.Tensor:
        """
        Get predictions from a single model.
        
        Args:
            texts: List of input texts
            model_name: Name of the model to use
            
        Returns:
            Tensor of logits [batch_size, seq_len, num_labels]
        """
        model = self.models[model_name]
        inputs = self.tokenize_inputs(texts, model_name)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        return logits
    
    def ensemble_predict_hard(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Hard voting ensemble prediction.
        
        Args:
            texts: List of input texts
            
        Returns:
            Tuple of (ensemble_predictions, confidence_scores)
        """
        all_predictions = []
        
        # Get predictions from each model
        for model_name in self.models.keys():
            logits = self.predict_single_model(texts, model_name)
            predictions = torch.argmax(logits, dim=-1)
            all_predictions.append(predictions)
        
        # Stack predictions [num_models, batch_size, seq_len]
        stacked_predictions = torch.stack(all_predictions, dim=0)
        
        # Majority voting
        ensemble_predictions = torch.mode(stacked_predictions, dim=0)[0]
        
        # Calculate confidence as agreement ratio
        agreement = (stacked_predictions == ensemble_predictions.unsqueeze(0)).float()
        confidence_scores = torch.mean(agreement, dim=0)
        
        return ensemble_predictions, confidence_scores
    
    def ensemble_predict_soft(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Soft voting ensemble prediction with temperature scaling.
        
        Args:
            texts: List of input texts
            
        Returns:
            Tuple of (ensemble_logits, ensemble_predictions)
        """
        all_logits = []
        
        # Get logits from each model
        for model_name in self.models.keys():
            logits = self.predict_single_model(texts, model_name)
            # Apply temperature scaling
            scaled_logits = logits / self.temperature
            all_logits.append(scaled_logits)
        
        # Average the logits
        ensemble_logits = torch.mean(torch.stack(all_logits, dim=0), dim=0)
        ensemble_predictions = torch.argmax(ensemble_logits, dim=-1)
        
        return ensemble_logits, ensemble_predictions
    
    def predict(self, texts: List[str]) -> Dict:
        """
        Make ensemble predictions.
        
        Args:
            texts: List of input texts
            
        Returns:
            Dictionary containing predictions and logits
        """
        if not self.models:
            raise ValueError("No models loaded. Call load_models() first.")
        
        if self.voting_strategy == "hard":
            predictions, confidence = self.ensemble_predict_hard(texts)
            return {
                "predictions": predictions,
                "confidence": confidence,
                "logits": None
            }
        else:  # soft voting
            logits, predictions = self.ensemble_predict_soft(texts)
            return {
                "predictions": predictions,
                "confidence": torch.softmax(logits, dim=-1),
                "logits": logits
            }
    
    def generate_soft_labels(self, texts: List[str]) -> torch.Tensor:
        """
        Generate soft labels for knowledge distillation.
        
        Args:
            texts: List of input texts
            
        Returns:
            Soft probability distributions [batch_size, seq_len, num_labels]
        """
        results = self.predict(texts)
        
        if results["logits"] is not None:
            # Use temperature-scaled soft predictions
            soft_labels = torch.softmax(results["logits"] / self.temperature, dim=-1)
        else:
            # Convert hard predictions to soft (one-hot)
            predictions = results["predictions"]
            num_labels = len(self.config['labels'])
            soft_labels = torch.zeros(predictions.shape + (num_labels,), device=self.device)
            soft_labels.scatter_(-1, predictions.unsqueeze(-1), 1.0)
        
        return soft_labels
    
    def evaluate_ensemble(self, test_texts: List[str], test_labels: List[List[str]]) -> Dict:
        """
        Evaluate ensemble performance.
        
        Args:
            test_texts: List of test texts
            test_labels: List of test label sequences
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Convert labels to IDs
        test_label_ids = [
            [self.label_to_id[label] for label in seq_labels]
            for seq_labels in test_labels
        ]
        
        # Get ensemble predictions
        results = self.predict(test_texts)
        predictions = results["predictions"].cpu().numpy()
        
        # Calculate metrics
        from seqeval.metrics import f1_score, precision_score, recall_score
        
        # Convert back to label strings for evaluation
        pred_labels = []
        true_labels = []
        
        for pred_seq, true_seq in zip(predictions, test_label_ids):
            pred_labels.append([self.id_to_label[p] for p in pred_seq[:len(true_seq)]])
            true_labels.append([self.id_to_label[t] for t in true_seq])
        
        metrics = {
            "precision": precision_score(true_labels, pred_labels),
            "recall": recall_score(true_labels, pred_labels),
            "f1": f1_score(true_labels, pred_labels),
        }
        
        logger.info(f"Ensemble evaluation metrics: {metrics}")
        return metrics
    
    def save_ensemble_config(self, output_path: str, finetuned_models: Dict[str, str]) -> None:
        """Save ensemble configuration for later loading."""
        ensemble_config = {
            "models": finetuned_models,
            "voting_strategy": self.voting_strategy,
            "temperature": self.temperature,
            "labels": self.config['labels']
        }
        
        with open(output_path, 'w') as f:
            yaml.safe_dump(ensemble_config, f)
        
        logger.info(f"Ensemble configuration saved to {output_path}")

def main():
    """Main function to create and evaluate ensemble."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create ensemble of finetuned NER models")
    parser.add_argument("--finetuned_models_dir", type=str, required=True,
                       help="Directory containing finetuned models")
    parser.add_argument("--test_data_path", type=str,
                       help="Path to test data for evaluation")
    parser.add_argument("--config", type=str, default="../configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output_dir", type=str, default="../outputs/ensemble",
                       help="Output directory for ensemble configuration")
    
    args = parser.parse_args()
    
    # Initialize ensemble
    ensemble = MedicalNERTeacherEnsemble(args.config)
    
    # Load finetuned models
    finetuned_models = {}
    for model_dir in os.listdir(args.finetuned_models_dir):
        model_path = os.path.join(args.finetuned_models_dir, model_dir)
        if os.path.isdir(model_path):
            # Extract model name
            model_name = model_dir.replace('-ner', '').replace('-', '/')
            finetuned_models[model_name] = model_path
    
    # Load models into ensemble
    ensemble.load_models(finetuned_models)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save ensemble configuration
    config_path = os.path.join(args.output_dir, "ensemble_config.yaml")
    ensemble.save_ensemble_config(config_path, finetuned_models)
    
    # Evaluate if test data provided
    if args.test_data_path:
        from utils.data_utils import MedicalDataProcessor
        data_processor = MedicalDataProcessor("bert-base-uncased")
        test_data = data_processor.load_ner_data(args.test_data_path)
        
        metrics = ensemble.evaluate_ensemble(
            test_data['sentences'],
            test_data['labels']
        )
        
        logger.info("Ensemble created and evaluated successfully!")
    else:
        logger.info("Ensemble created successfully!")

if __name__ == "__main__":
    main()