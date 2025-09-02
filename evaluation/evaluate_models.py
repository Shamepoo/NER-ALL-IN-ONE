import torch
import yaml
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report as seq_classification_report
import os
import logging
from typing import Dict, List, Tuple, Optional
import json
import time
import sys
sys.path.append('..')
from utils.data_utils import MedicalDataProcessor, create_label_mappings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalNEREvaluator:
    """Comprehensive evaluation suite for medical NER models."""
    
    def __init__(self, config_path: str = "../configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_id, self.id_to_label = create_label_mappings(self.config['labels'])
        
        logger.info(f"Using device: {self.device}")
    
    def load_model_and_tokenizer(self, model_path: str) -> Tuple:
        """Load model and tokenizer from path."""
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        model.to(self.device)
        model.eval()
        return model, tokenizer
    
    def predict_batch(self, model, tokenizer, texts: List[str]) -> List[List[str]]:
        """Make predictions on a batch of texts."""
        predictions = []
        
        # Create NER pipeline
        ner_pipeline = pipeline(
            "ner",
            model=model,
            tokenizer=tokenizer,
            device=0 if self.device.type == "cuda" else -1,
            aggregation_strategy="simple"
        )
        
        for text in texts:
            try:
                # Get predictions
                pred_entities = ner_pipeline(text)
                
                # Convert to token-level predictions
                tokens = tokenizer.tokenize(text)
                token_predictions = ["O"] * len(tokens)
                
                # Map entity predictions to tokens
                for entity in pred_entities:
                    start_token = tokenizer.convert_ids_to_tokens(
                        tokenizer.encode(text[:entity['start']], add_special_tokens=False)
                    )
                    end_token = tokenizer.convert_ids_to_tokens(
                        tokenizer.encode(text[:entity['end']], add_special_tokens=False)
                    )
                    
                    start_idx = len(start_token)
                    end_idx = len(end_token)
                    
                    if start_idx < len(token_predictions) and end_idx <= len(token_predictions):
                        for i in range(start_idx, min(end_idx, len(token_predictions))):
                            if i == start_idx:
                                token_predictions[i] = f"B-{entity['entity_group']}"
                            else:
                                token_predictions[i] = f"I-{entity['entity_group']}"
                
                predictions.append(token_predictions)
                
            except Exception as e:
                logger.warning(f"Error processing text: {str(e)}")
                predictions.append(["O"] * len(tokenizer.tokenize(text)))
        
        return predictions
    
    def evaluate_model(self, model_path: str, test_data_path: str) -> Dict:
        """Comprehensive evaluation of a single model."""
        logger.info(f"Evaluating model at {model_path}")
        
        # Load model
        model, tokenizer = self.load_model_and_tokenizer(model_path)
        
        # Load test data
        data_processor = MedicalDataProcessor(model_path)
        test_data = data_processor.load_ner_data(test_data_path)
        
        # Convert sentences to strings for prediction
        test_texts = [" ".join(sentence) for sentence in test_data['sentences']]
        true_labels = test_data['labels']
        
        # Measure inference time
        start_time = time.time()
        predictions = self.predict_batch(model, tokenizer, test_texts)
        inference_time = time.time() - start_time
        
        # Align predictions with true labels
        aligned_predictions = []
        aligned_true_labels = []
        
        for pred, true in zip(predictions, true_labels):
            # Truncate to same length
            min_len = min(len(pred), len(true))
            aligned_predictions.append(pred[:min_len])
            aligned_true_labels.append(true[:min_len])
        
        # Calculate metrics
        metrics = {
            "precision": precision_score(aligned_true_labels, aligned_predictions),
            "recall": recall_score(aligned_true_labels, aligned_predictions),
            "f1": f1_score(aligned_true_labels, aligned_predictions),
            "inference_time": inference_time,
            "avg_time_per_sample": inference_time / len(test_texts),
            "classification_report": seq_classification_report(aligned_true_labels, aligned_predictions)
        }
        
        # Model size metrics
        model_size = sum(p.numel() for p in model.parameters())
        metrics["model_parameters"] = model_size
        
        logger.info(f"Model evaluation completed:")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  Parameters: {model_size:,}")
        logger.info(f"  Avg inference time: {metrics['avg_time_per_sample']:.4f}s")
        
        return metrics
    
    def compare_models(self, model_paths: Dict[str, str], test_data_path: str) -> Dict:
        """Compare multiple models on the same test data."""
        logger.info("Comparing multiple models...")
        
        results = {}
        
        for model_name, model_path in model_paths.items():
            try:
                metrics = self.evaluate_model(model_path, test_data_path)
                results[model_name] = metrics
            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {str(e)}")
        
        return results
    
    def create_comparison_plots(self, comparison_results: Dict, output_dir: str) -> None:
        """Create visualization plots for model comparison."""
        logger.info("Creating comparison plots...")
        
        # Prepare data for plotting
        models = list(comparison_results.keys())
        f1_scores = [comparison_results[model]["f1"] for model in models]
        precision_scores = [comparison_results[model]["precision"] for model in models]
        recall_scores = [comparison_results[model]["recall"] for model in models]
        inference_times = [comparison_results[model]["avg_time_per_sample"] for model in models]
        model_sizes = [comparison_results[model]["model_parameters"] / 1e6 for model in models]  # In millions
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # F1, Precision, Recall comparison
        ax1 = axes[0, 0]
        x_pos = np.arange(len(models))
        width = 0.25
        
        ax1.bar(x_pos - width, f1_scores, width, label='F1', alpha=0.8)
        ax1.bar(x_pos, precision_scores, width, label='Precision', alpha=0.8)
        ax1.bar(x_pos + width, recall_scores, width, label='Recall', alpha=0.8)
        
        ax1.set_xlabel('Models')
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Inference time comparison
        ax2 = axes[0, 1]
        ax2.bar(models, inference_times, alpha=0.8, color='orange')
        ax2.set_xlabel('Models')
        ax2.set_ylabel('Avg Inference Time (s)')
        ax2.set_title('Inference Speed Comparison')
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        # Model size comparison
        ax3 = axes[1, 0]
        ax3.bar(models, model_sizes, alpha=0.8, color='green')
        ax3.set_xlabel('Models')
        ax3.set_ylabel('Parameters (Millions)')
        ax3.set_title('Model Size Comparison')
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
        
        # Performance vs Size scatter plot
        ax4 = axes[1, 1]
        scatter = ax4.scatter(model_sizes, f1_scores, s=100, alpha=0.7)
        
        # Add model labels
        for i, model in enumerate(models):
            ax4.annotate(model, (model_sizes[i], f1_scores[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax4.set_xlabel('Parameters (Millions)')
        ax4.set_ylabel('F1 Score')
        ax4.set_title('Performance vs Model Size')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Comparison plots saved to {output_dir}/model_comparison.png")
    
    def create_detailed_report(self, comparison_results: Dict, output_dir: str) -> None:
        """Create a detailed evaluation report."""
        logger.info("Creating detailed evaluation report...")
        
        # Create DataFrame for easier manipulation
        report_data = []
        for model_name, metrics in comparison_results.items():
            report_data.append({
                'Model': model_name,
                'F1 Score': metrics['f1'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'Parameters (M)': metrics['model_parameters'] / 1e6,
                'Avg Inference Time (s)': metrics['avg_time_per_sample'],
                'Total Inference Time (s)': metrics['inference_time']
            })
        
        df = pd.DataFrame(report_data)
        df = df.sort_values('F1 Score', ascending=False)
        
        # Save CSV report
        csv_path = os.path.join(output_dir, 'evaluation_report.csv')
        df.to_csv(csv_path, index=False)
        
        # Create markdown report
        md_path = os.path.join(output_dir, 'evaluation_report.md')
        with open(md_path, 'w') as f:
            f.write("# Medical NER Model Evaluation Report\n\n")
            f.write("## Summary\n\n")
            f.write(f"- **Total Models Evaluated**: {len(comparison_results)}\n")
            f.write(f"- **Best F1 Score**: {df['F1 Score'].max():.4f} ({df.iloc[0]['Model']})\n")
            f.write(f"- **Fastest Model**: {df.loc[df['Avg Inference Time (s)'].idxmin(), 'Model']} "
                   f"({df['Avg Inference Time (s)'].min():.4f}s)\n")
            f.write(f"- **Smallest Model**: {df.loc[df['Parameters (M)'].idxmin(), 'Model']} "
                   f"({df['Parameters (M)'].min():.1f}M parameters)\n\n")
            
            f.write("## Detailed Results\n\n")
            f.write(df.to_markdown(index=False, floatfmt=".4f"))
            
            f.write("\n\n## Performance Analysis\n\n")
            
            # Best performing model
            best_model = df.iloc[0]['Model']
            f.write(f"### Best Performing Model: {best_model}\n")
            f.write(f"- F1 Score: {df.iloc[0]['F1 Score']:.4f}\n")
            f.write(f"- Parameters: {df.iloc[0]['Parameters (M)']:.1f}M\n")
            f.write(f"- Inference Time: {df.iloc[0]['Avg Inference Time (s)']:.4f}s\n\n")
            
            # Most efficient model (best F1/parameter ratio)
            df['Efficiency'] = df['F1 Score'] / df['Parameters (M)']
            most_efficient = df.loc[df['Efficiency'].idxmax(), 'Model']
            f.write(f"### Most Efficient Model: {most_efficient}\n")
            f.write(f"- F1/Parameter Ratio: {df['Efficiency'].max():.6f}\n")
            f.write(f"- F1 Score: {df.loc[df['Efficiency'].idxmax(), 'F1 Score']:.4f}\n")
            f.write(f"- Parameters: {df.loc[df['Efficiency'].idxmax(), 'Parameters (M)']:.1f}M\n\n")
            
            # Classification reports
            f.write("## Detailed Classification Reports\n\n")
            for model_name, metrics in comparison_results.items():
                f.write(f"### {model_name}\n")
                f.write("```\n")
                f.write(metrics['classification_report'])
                f.write("\n```\n\n")
        
        logger.info(f"Detailed report saved to {md_path}")
    
    def benchmark_inference_speed(self, model_paths: Dict[str, str], 
                                 sample_texts: List[str], num_runs: int = 5) -> Dict:
        """Benchmark inference speed across multiple runs."""
        logger.info("Benchmarking inference speed...")
        
        results = {}
        
        for model_name, model_path in model_paths.items():
            try:
                model, tokenizer = self.load_model_and_tokenizer(model_path)
                
                times = []
                for run in range(num_runs):
                    start_time = time.time()
                    _ = self.predict_batch(model, tokenizer, sample_texts)
                    end_time = time.time()
                    times.append(end_time - start_time)
                
                results[model_name] = {
                    "avg_time": np.mean(times),
                    "std_time": np.std(times),
                    "min_time": np.min(times),
                    "max_time": np.max(times)
                }
                
            except Exception as e:
                logger.error(f"Failed to benchmark {model_name}: {str(e)}")
        
        return results

def main():
    """Main function for model evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate medical NER models")
    parser.add_argument("--test_data_path", type=str, required=True,
                       help="Path to test data")
    parser.add_argument("--models_config", type=str,
                       help="JSON file with model paths")
    parser.add_argument("--model_path", type=str,
                       help="Single model path to evaluate")
    parser.add_argument("--output_dir", type=str, default="../outputs/evaluation",
                       help="Output directory for evaluation results")
    parser.add_argument("--config", type=str, default="../configs/config.yaml",
                       help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = MedicalNEREvaluator(args.config)
    
    if args.model_path:
        # Evaluate single model
        metrics = evaluator.evaluate_model(args.model_path, args.test_data_path)
        
        # Save results
        with open(os.path.join(args.output_dir, 'single_model_results.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info("Single model evaluation completed!")
        
    elif args.models_config:
        # Load models configuration
        with open(args.models_config, 'r') as f:
            model_paths = json.load(f)
        
        # Compare models
        comparison_results = evaluator.compare_models(model_paths, args.test_data_path)
        
        # Create visualizations and reports
        evaluator.create_comparison_plots(comparison_results, args.output_dir)
        evaluator.create_detailed_report(comparison_results, args.output_dir)
        
        # Save raw results
        with open(os.path.join(args.output_dir, 'comparison_results.json'), 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        logger.info("Model comparison completed!")
        
    else:
        logger.error("Please provide either --model_path or --models_config")

if __name__ == "__main__":
    main()