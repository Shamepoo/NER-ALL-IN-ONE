import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import numpy as np
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset
import os
import logging
from typing import Dict, List, Tuple, Optional
from seqeval.metrics import f1_score, precision_score, recall_score
import sys
sys.path.append('..')
from utils.data_utils import MedicalDataProcessor, create_label_mappings, split_dataset
from ensemble.ensemble_models import MedicalNERTeacherEnsemble

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DistillationTrainingArguments(TrainingArguments):
    """Extended training arguments for knowledge distillation."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = kwargs.get('alpha', 0.7)
        self.temperature = kwargs.get('temperature', 4.0)

class DistillationTrainer(Trainer):
    """Custom trainer for knowledge distillation."""
    
    def __init__(self, teacher_ensemble=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_ensemble = teacher_ensemble
        self.alpha = getattr(self.args, 'alpha', 0.7)
        self.temperature = getattr(self.args, 'temperature', 4.0)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Compute distillation loss combining student loss and teacher knowledge.
        
        Loss = α * L_CE(y_true, y_student) + (1-α) * L_KL(y_teacher, y_student)
        """
        # Get student outputs
        outputs = model(**inputs)
        student_logits = outputs.logits
        
        # Calculate standard cross-entropy loss
        if "labels" in inputs:
            labels = inputs["labels"]
            loss_fct = nn.CrossEntropyLoss()
            
            # Reshape for loss calculation
            active_loss = inputs["attention_mask"].view(-1) == 1
            active_logits = student_logits.view(-1, model.config.num_labels)
            active_labels = torch.where(
                active_loss,
                labels.view(-1),
                torch.tensor(loss_fct.ignore_index).type_as(labels)
            )
            
            student_loss = loss_fct(active_logits, active_labels)
        else:
            student_loss = torch.tensor(0.0, device=student_logits.device)
        
        # Get teacher predictions if ensemble is available
        if self.teacher_ensemble is not None:
            with torch.no_grad():
                # Convert inputs to text format for teacher
                input_ids = inputs["input_ids"]
                texts = []
                
                for batch_idx in range(input_ids.shape[0]):
                    # Decode tokens back to text (simplified)
                    tokens = self.tokenizer.convert_ids_to_tokens(input_ids[batch_idx])
                    text = self.tokenizer.convert_tokens_to_string(tokens)
                    texts.append(text)
                
                # Get teacher soft labels
                teacher_logits = self.teacher_ensemble.predict(texts)["logits"]
                
                if teacher_logits is not None:
                    # Ensure same shape as student logits
                    min_seq_len = min(teacher_logits.shape[1], student_logits.shape[1])
                    teacher_logits_trimmed = teacher_logits[:, :min_seq_len, :]
                    student_logits_trimmed = student_logits[:, :min_seq_len, :]
                    
                    # Calculate KL divergence loss
                    teacher_probs = F.softmax(teacher_logits_trimmed / self.temperature, dim=-1)
                    student_log_probs = F.log_softmax(student_logits_trimmed / self.temperature, dim=-1)
                    
                    kl_loss = F.kl_div(
                        student_log_probs.view(-1, student_log_probs.shape[-1]),
                        teacher_probs.view(-1, teacher_probs.shape[-1]),
                        reduction='batchmean'
                    ) * (self.temperature ** 2)
                    
                    # Combined loss
                    total_loss = self.alpha * student_loss + (1 - self.alpha) * kl_loss
                else:
                    total_loss = student_loss
        else:
            total_loss = student_loss
        
        return (total_loss, outputs) if return_outputs else total_loss

class MedicalNERDistiller:
    """Knowledge distillation for medical NER."""
    
    def __init__(self, config_path: str = "../configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_id, self.id_to_label = create_label_mappings(self.config['labels'])
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Distillation temperature: {self.config['distillation']['temperature']}")
        logger.info(f"Distillation alpha: {self.config['distillation']['alpha']}")
    
    def load_teacher_ensemble(self, ensemble_config_path: str) -> MedicalNERTeacherEnsemble:
        """Load the teacher ensemble from configuration."""
        logger.info("Loading teacher ensemble...")
        
        with open(ensemble_config_path, 'r') as f:
            ensemble_config = yaml.safe_load(f)
        
        teacher_ensemble = MedicalNERTeacherEnsemble()
        teacher_ensemble.load_models(ensemble_config['models'])
        
        logger.info("Teacher ensemble loaded successfully")
        return teacher_ensemble
    
    def prepare_student_model(self, student_model_name: str) -> Tuple:
        """Initialize student model and tokenizer."""
        logger.info(f"Initializing student model: {student_model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(student_model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            student_model_name,
            num_labels=len(self.config['labels']),
            id2label=self.id_to_label,
            label2id=self.label_to_id,
        )
        
        return model, tokenizer
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation."""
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
    
    def distill_model(self, teacher_ensemble: MedicalNERTeacherEnsemble,
                     ner_data_path: str, output_dir: str) -> str:
        """
        Perform knowledge distillation.
        
        Args:
            teacher_ensemble: Trained teacher ensemble
            ner_data_path: Path to NER training data
            output_dir: Directory to save distilled model
            
        Returns:
            Path to distilled model
        """
        logger.info("Starting knowledge distillation...")
        
        # Prepare student model
        student_model, student_tokenizer = self.prepare_student_model(
            self.config['models']['student_model']
        )
        
        # Prepare training data
        data_processor = MedicalDataProcessor(
            tokenizer_name=self.config['models']['student_model'],
            max_length=self.config['finetune']['max_length']
        )
        
        # Load NER data
        ner_data = data_processor.load_ner_data(ner_data_path)
        ner_dataset = data_processor.prepare_ner_dataset(
            ner_data['sentences'],
            ner_data['labels'],
            self.label_to_id
        )
        
        # Split dataset
        dataset_splits = split_dataset(ner_dataset)
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(
            student_tokenizer, pad_to_multiple_of=8
        )
        
        # Training arguments with distillation parameters
        training_args = DistillationTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config['distillation']['epochs'],
            per_device_train_batch_size=self.config['distillation']['batch_size'],
            per_device_eval_batch_size=self.config['distillation']['batch_size'],
            learning_rate=self.config['distillation']['learning_rate'],
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            alpha=self.config['distillation']['alpha'],
            temperature=self.config['distillation']['temperature'],
        )
        
        # Initialize distillation trainer
        trainer = DistillationTrainer(
            teacher_ensemble=teacher_ensemble,
            model=student_model,
            args=training_args,
            train_dataset=dataset_splits['train'],
            eval_dataset=dataset_splits['validation'],
            tokenizer=student_tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # Train the student model
        logger.info("Training student model with knowledge distillation...")
        trainer.train()
        
        # Evaluate on test set
        if 'test' in dataset_splits:
            test_results = trainer.evaluate(dataset_splits['test'])
            logger.info(f"Student model test results: {test_results}")
        
        # Save the distilled model
        trainer.save_model()
        student_tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Knowledge distillation completed. Model saved to {output_dir}")
        return output_dir
    
    def compare_models(self, teacher_ensemble_path: str, student_model_path: str,
                      test_data_path: str) -> Dict:
        """Compare teacher ensemble and student model performance."""
        logger.info("Comparing teacher ensemble and student model...")
        
        # Load test data
        data_processor = MedicalDataProcessor("bert-base-uncased")
        test_data = data_processor.load_ner_data(test_data_path)
        
        # Evaluate teacher ensemble
        teacher_ensemble = self.load_teacher_ensemble(teacher_ensemble_path)
        teacher_metrics = teacher_ensemble.evaluate_ensemble(
            test_data['sentences'],
            test_data['labels']
        )
        
        # Evaluate student model
        student_tokenizer = AutoTokenizer.from_pretrained(student_model_path)
        student_model = AutoModelForTokenClassification.from_pretrained(student_model_path)
        
        # Prepare student data
        student_processor = MedicalDataProcessor(student_model_path)
        student_dataset = student_processor.prepare_ner_dataset(
            test_data['sentences'],
            test_data['labels'],
            self.label_to_id
        )
        
        # Evaluate student
        trainer = Trainer(
            model=student_model,
            tokenizer=student_tokenizer,
            compute_metrics=self.compute_metrics,
        )
        
        student_metrics = trainer.evaluate(student_dataset)
        
        # Compare results
        comparison = {
            "teacher_metrics": teacher_metrics,
            "student_metrics": {
                "precision": student_metrics["eval_precision"],
                "recall": student_metrics["eval_recall"],
                "f1": student_metrics["eval_f1"],
            },
            "performance_retention": {
                "precision_ratio": student_metrics["eval_precision"] / teacher_metrics["precision"],
                "recall_ratio": student_metrics["eval_recall"] / teacher_metrics["recall"],
                "f1_ratio": student_metrics["eval_f1"] / teacher_metrics["f1"],
            }
        }
        
        logger.info("Model comparison completed:")
        logger.info(f"Teacher F1: {teacher_metrics['f1']:.4f}")
        logger.info(f"Student F1: {student_metrics['eval_f1']:.4f}")
        logger.info(f"F1 retention: {comparison['performance_retention']['f1_ratio']:.4f}")
        
        return comparison

def main():
    """Main function for knowledge distillation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Knowledge distillation for medical NER")
    parser.add_argument("--ensemble_config_path", type=str, required=True,
                       help="Path to teacher ensemble configuration")
    parser.add_argument("--ner_data_path", type=str, required=True,
                       help="Path to NER training data")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for distilled model")
    parser.add_argument("--test_data_path", type=str,
                       help="Path to test data for comparison")
    parser.add_argument("--config", type=str, default="../configs/config.yaml",
                       help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Initialize distiller
    distiller = MedicalNERDistiller(args.config)
    
    # Load teacher ensemble
    teacher_ensemble = distiller.load_teacher_ensemble(args.ensemble_config_path)
    
    # Perform knowledge distillation
    student_model_path = distiller.distill_model(
        teacher_ensemble,
        args.ner_data_path,
        args.output_dir
    )
    
    # Compare models if test data provided
    if args.test_data_path:
        comparison = distiller.compare_models(
            args.ensemble_config_path,
            student_model_path,
            args.test_data_path
        )
        
        # Save comparison results
        import json
        with open(os.path.join(args.output_dir, "model_comparison.json"), 'w') as f:
            json.dump(comparison, f, indent=2)
    
    logger.info("Knowledge distillation pipeline completed successfully!")

if __name__ == "__main__":
    main()