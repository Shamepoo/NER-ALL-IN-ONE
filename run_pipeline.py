#!/usr/bin/env python3
"""
Complete Medical NER Pipeline Runner

This script orchestrates the entire medical NER pipeline:
1. Pretraining multiple BERT-like models on medical data
2. Finetuning models on annotated NER data
3. Creating ensemble teacher model
4. Knowledge distillation to create compact student model
5. Evaluation and comparison
"""

import os
import sys
import yaml
import argparse
import logging
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pretrain.pretrain_models import MedicalPretrainer
from finetune.finetune_ner import MedicalNERFinetuner
from ensemble.ensemble_models import MedicalNERTeacherEnsemble
from distillation.knowledge_distillation import MedicalNERDistiller
from evaluation.evaluate_models import MedicalNEREvaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MedicalNERPipeline:
    """Complete pipeline for medical NER model development."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize pipeline with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.config_path = config_path
        self.output_dir = self.config['data']['output_dir']
        
        # Create output directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'pretrained_models'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'finetuned_models'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'ensemble'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'distilled_model'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'evaluation'), exist_ok=True)
        
        logger.info(f"Pipeline initialized with output directory: {self.output_dir}")
    
    def step1_pretrain_models(self, medical_corpus_dir: str) -> dict:
        """Step 1: Pretrain multiple BERT-like models on medical data."""
        logger.info("=== STEP 1: PRETRAINING MODELS ===")
        
        pretrainer = MedicalPretrainer(self.config_path)
        pretrained_models = pretrainer.pretrain_all_models(medical_corpus_dir)
        
        # Save pretrained models info
        info_path = os.path.join(self.output_dir, 'pretrained_models_info.json')
        with open(info_path, 'w') as f:
            json.dump(pretrained_models, f, indent=2)
        
        logger.info(f"Pretraining completed. Models saved info: {info_path}")
        return pretrained_models
    
    def step2_finetune_models(self, pretrained_models: dict, ner_data_path: str) -> dict:
        """Step 2: Finetune models on annotated NER data."""
        logger.info("=== STEP 2: FINETUNING MODELS ===")
        
        finetuner = MedicalNERFinetuner(self.config_path)
        finetuned_models = finetuner.finetune_all_models(pretrained_models, ner_data_path)
        
        # Save finetuned models info
        info_path = os.path.join(self.output_dir, 'finetuned_models_info.json')
        with open(info_path, 'w') as f:
            json.dump(finetuned_models, f, indent=2)
        
        logger.info(f"Finetuning completed. Models saved info: {info_path}")
        return finetuned_models
    
    def step3_create_ensemble(self, finetuned_models: dict, test_data_path: str = None) -> str:
        """Step 3: Create ensemble teacher model."""
        logger.info("=== STEP 3: CREATING ENSEMBLE TEACHER ===")
        
        ensemble = MedicalNERTeacherEnsemble(self.config_path)
        ensemble.load_models(finetuned_models)
        
        # Save ensemble configuration
        ensemble_dir = os.path.join(self.output_dir, 'ensemble')
        config_path = os.path.join(ensemble_dir, 'ensemble_config.yaml')
        ensemble.save_ensemble_config(config_path, finetuned_models)
        
        # Evaluate ensemble if test data provided
        if test_data_path:
            from utils.data_utils import MedicalDataProcessor
            data_processor = MedicalDataProcessor("bert-base-uncased")
            test_data = data_processor.load_ner_data(test_data_path)
            
            metrics = ensemble.evaluate_ensemble(
                test_data['sentences'],
                test_data['labels']
            )
            
            # Save ensemble evaluation
            eval_path = os.path.join(ensemble_dir, 'ensemble_evaluation.json')
            with open(eval_path, 'w') as f:
                json.dump(metrics, f, indent=2)
        
        logger.info(f"Ensemble created. Configuration saved: {config_path}")
        return config_path
    
    def step4_knowledge_distillation(self, ensemble_config_path: str, ner_data_path: str) -> str:
        """Step 4: Knowledge distillation to create student model."""
        logger.info("=== STEP 4: KNOWLEDGE DISTILLATION ===")
        
        distiller = MedicalNERDistiller(self.config_path)
        
        # Load teacher ensemble
        teacher_ensemble = distiller.load_teacher_ensemble(ensemble_config_path)
        
        # Perform distillation
        student_output_dir = os.path.join(self.output_dir, 'distilled_model')
        student_model_path = distiller.distill_model(
            teacher_ensemble,
            ner_data_path,
            student_output_dir
        )
        
        logger.info(f"Knowledge distillation completed. Student model: {student_model_path}")
        return student_model_path
    
    def step5_evaluation(self, finetuned_models: dict, student_model_path: str, 
                        test_data_path: str, ensemble_config_path: str = None) -> dict:
        """Step 5: Comprehensive evaluation and comparison."""
        logger.info("=== STEP 5: EVALUATION AND COMPARISON ===")
        
        evaluator = MedicalNEREvaluator(self.config_path)
        eval_output_dir = os.path.join(self.output_dir, 'evaluation')
        
        # Prepare models for comparison
        models_to_compare = finetuned_models.copy()
        models_to_compare['distilled_student'] = student_model_path
        
        # Compare all models
        comparison_results = evaluator.compare_models(models_to_compare, test_data_path)
        
        # Create visualizations and reports
        evaluator.create_comparison_plots(comparison_results, eval_output_dir)
        evaluator.create_detailed_report(comparison_results, eval_output_dir)
        
        # Save comparison results
        results_path = os.path.join(eval_output_dir, 'final_comparison_results.json')
        with open(results_path, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        # Compare teacher ensemble vs student if ensemble config available
        if ensemble_config_path:
            try:
                distiller = MedicalNERDistiller(self.config_path)
                teacher_vs_student = distiller.compare_models(
                    ensemble_config_path,
                    student_model_path,
                    test_data_path
                )
                
                comparison_path = os.path.join(eval_output_dir, 'teacher_student_comparison.json')
                with open(comparison_path, 'w') as f:
                    json.dump(teacher_vs_student, f, indent=2)
                
                logger.info(f"Teacher vs Student comparison saved: {comparison_path}")
                
            except Exception as e:
                logger.warning(f"Could not compare teacher ensemble vs student: {str(e)}")
        
        logger.info(f"Evaluation completed. Results saved in: {eval_output_dir}")
        return comparison_results
    
    def run_complete_pipeline(self, medical_corpus_dir: str, ner_data_path: str, 
                            test_data_path: str = None) -> dict:
        """Run the complete pipeline from start to finish."""
        logger.info("=== STARTING COMPLETE MEDICAL NER PIPELINE ===")
        
        pipeline_results = {}
        
        try:
            # Step 1: Pretrain models
            pretrained_models = self.step1_pretrain_models(medical_corpus_dir)
            pipeline_results['pretrained_models'] = pretrained_models
            
            # Step 2: Finetune models
            finetuned_models = self.step2_finetune_models(pretrained_models, ner_data_path)
            pipeline_results['finetuned_models'] = finetuned_models
            
            # Step 3: Create ensemble
            ensemble_config_path = self.step3_create_ensemble(finetuned_models, test_data_path)
            pipeline_results['ensemble_config'] = ensemble_config_path
            
            # Step 4: Knowledge distillation
            student_model_path = self.step4_knowledge_distillation(ensemble_config_path, ner_data_path)
            pipeline_results['student_model'] = student_model_path
            
            # Step 5: Evaluation
            if test_data_path:
                evaluation_results = self.step5_evaluation(
                    finetuned_models, 
                    student_model_path, 
                    test_data_path, 
                    ensemble_config_path
                )
                pipeline_results['evaluation'] = evaluation_results
            
            # Save complete pipeline results
            final_results_path = os.path.join(self.output_dir, 'pipeline_results.json')
            with open(final_results_path, 'w') as f:
                json.dump(pipeline_results, f, indent=2)
            
            logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")
            logger.info(f"All results saved in: {self.output_dir}")
            logger.info(f"Final results: {final_results_path}")
            
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Pipeline failed at some step: {str(e)}")
            raise
    
    def resume_from_step(self, step: int, **kwargs) -> dict:
        """Resume pipeline from a specific step."""
        logger.info(f"=== RESUMING PIPELINE FROM STEP {step} ===")
        
        if step == 1:
            return self.run_complete_pipeline(**kwargs)
        
        # Load previous results
        results_path = os.path.join(self.output_dir, 'pipeline_results.json')
        if not os.path.exists(results_path):
            logger.error("No previous pipeline results found. Cannot resume.")
            raise FileNotFoundError("Pipeline results not found")
        
        with open(results_path, 'r') as f:
            previous_results = json.load(f)
        
        if step == 2:
            if 'pretrained_models' not in previous_results:
                logger.error("Pretrained models not found. Cannot resume from step 2.")
                raise ValueError("Pretrained models not available")
            
            finetuned_models = self.step2_finetune_models(
                previous_results['pretrained_models'], 
                kwargs['ner_data_path']
            )
            # Continue with remaining steps...
            
        # Add logic for other steps as needed
        logger.info("Resume functionality can be extended based on requirements")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Medical NER Complete Pipeline")
    
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="Configuration file path")
    parser.add_argument("--medical_corpus_dir", type=str, required=True,
                       help="Directory containing medical text corpus")
    parser.add_argument("--ner_data_path", type=str, required=True,
                       help="Path to annotated NER data")
    parser.add_argument("--test_data_path", type=str,
                       help="Path to test data for evaluation")
    parser.add_argument("--step", type=int, choices=[1, 2, 3, 4, 5],
                       help="Run only a specific step (1-5)")
    parser.add_argument("--resume_from", type=int, choices=[1, 2, 3, 4, 5],
                       help="Resume pipeline from a specific step")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = MedicalNERPipeline(args.config)
    
    if args.step:
        # Run specific step
        logger.info(f"Running only step {args.step}")
        
        if args.step == 1:
            pipeline.step1_pretrain_models(args.medical_corpus_dir)
        elif args.step == 2:
            # Load pretrained models info
            info_path = os.path.join(pipeline.output_dir, 'pretrained_models_info.json')
            with open(info_path, 'r') as f:
                pretrained_models = json.load(f)
            pipeline.step2_finetune_models(pretrained_models, args.ner_data_path)
        # Add other steps as needed
        
    elif args.resume_from:
        # Resume from specific step
        pipeline.resume_from_step(
            args.resume_from,
            medical_corpus_dir=args.medical_corpus_dir,
            ner_data_path=args.ner_data_path,
            test_data_path=args.test_data_path
        )
    else:
        # Run complete pipeline
        pipeline.run_complete_pipeline(
            args.medical_corpus_dir,
            args.ner_data_path,
            args.test_data_path
        )

if __name__ == "__main__":
    main()