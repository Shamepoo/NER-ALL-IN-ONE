import torch
import yaml
from transformers import (
    AutoTokenizer, AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments, Trainer
)
from datasets import Dataset
import os
import logging
from typing import List, Dict, Optional
import sys
sys.path.append('..')
from utils.data_utils import MedicalDataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalPretrainer:
    """Class for continued pretraining of BERT-like models on medical data."""
    
    def __init__(self, config_path: str = "../configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
    def pretrain_model(self, model_name: str, medical_texts: List[str], 
                      output_dir: str) -> str:
        """
        Pretrain a single model on medical text data.
        
        Args:
            model_name: Name of the base model to pretrain
            medical_texts: List of medical text documents
            output_dir: Directory to save the pretrained model
            
        Returns:
            Path to the saved pretrained model
        """
        logger.info(f"Starting pretraining for {model_name}")
        
        # Initialize tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForMaskedLM.from_pretrained(model_name)
        
        # Prepare data processor
        data_processor = MedicalDataProcessor(
            tokenizer_name=model_name,
            max_length=self.config['pretrain']['max_length']
        )
        
        # Prepare dataset
        dataset = data_processor.prepare_pretraining_data(medical_texts)
        
        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=0.15
        )
        
        # Training arguments - ensure all numeric values are properly typed
        model_output_dir = os.path.join(output_dir, f"{model_name.replace('/', '-')}-medical")
        training_args = TrainingArguments(
            output_dir=model_output_dir,
            overwrite_output_dir=True,
            num_train_epochs=int(self.config['pretrain']['epochs']),
            per_device_train_batch_size=int(self.config['pretrain']['batch_size']),
            save_steps=int(self.config['pretrain']['save_steps']),
            save_total_limit=3,
            prediction_loss_only=True,
            learning_rate=float(self.config['pretrain']['learning_rate']),
            warmup_steps=int(self.config['pretrain']['warmup_steps']),
            logging_steps=100,
            logging_dir=f"{model_output_dir}/logs",
            dataloader_pin_memory=False,
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=dataset,
        )
        
        # Train the model
        logger.info("Starting training...")
        trainer.train()
        
        # Save the final model
        trainer.save_model()
        tokenizer.save_pretrained(model_output_dir)
        
        logger.info(f"Pretraining completed. Model saved to {model_output_dir}")
        return model_output_dir
    
    def pretrain_all_models(self, medical_corpus_dir: str = None, 
                          use_huggingface: bool = True, 
                          hf_dataset: str = "ccdv/pubmed-summarization",
                          max_samples: Optional[int] = 10000) -> Dict[str, str]:
        """
        Pretrain all base models specified in config.
        
        Args:
            medical_corpus_dir: Directory containing medical text files (optional if using HF)
            use_huggingface: Whether to use Hugging Face datasets
            hf_dataset: Name of the Hugging Face dataset to use
            max_samples: Maximum number of samples to use for pretraining
            
        Returns:
            Dictionary mapping model names to their saved paths
        """
        # Load medical corpus
        data_processor = MedicalDataProcessor("bert-base-uncased")  # Temp tokenizer for loading
        
        # First try to load from local data directory
        local_data_path = "../data/pubmed-summarization"
        if os.path.exists(local_data_path):
            logger.info(f"Loading medical texts from local data: {local_data_path}")
            medical_texts = self._load_local_pubmed_data(local_data_path, max_samples)
            if medical_texts:
                logger.info(f"Successfully loaded {len(medical_texts)} texts from local data")
            else:
                logger.info("No texts found in local data, trying other methods...")
        else:
            medical_texts = []
        
        # Fallback to Hugging Face if local loading failed
        if not medical_texts and use_huggingface:
            logger.info(f"Loading medical texts from Hugging Face dataset: {hf_dataset}")
            medical_texts = data_processor.load_huggingface_pretraining_data(
                dataset_name=hf_dataset, 
                max_samples=max_samples
            )
        
        # Final fallback to medical corpus directory
        if not medical_texts and medical_corpus_dir:
            logger.info("Falling back to medical corpus directory...")
            medical_texts = data_processor.load_medical_corpus(medical_corpus_dir)
        
        if not medical_texts:
            logger.error("No medical texts found")
            return {}
        
        # Create output directory
        output_dir = os.path.join(self.config['data']['output_dir'], 'pretrained_models')
        os.makedirs(output_dir, exist_ok=True)
        
        pretrained_models = {}
        
        # Pretrain each model
        for model_name in self.config['models']['base_models']:
            try:
                model_path = self.pretrain_model(model_name, medical_texts, output_dir)
                pretrained_models[model_name] = model_path
                logger.info(f"Successfully pretrained {model_name}")
            except Exception as e:
                logger.error(f"Failed to pretrain {model_name}: {str(e)}")
        
        return pretrained_models

    def _load_local_pubmed_data(self, data_path: str, max_samples: Optional[int] = None) -> List[str]:
        """Load PubMed data from local parquet files."""
        import pandas as pd
        
        texts = []
        
        # Look for parquet files in document and section subdirectories
        for subdir in ["document", "section"]:
            subdir_path = os.path.join(data_path, subdir)
            if os.path.exists(subdir_path):
                parquet_files = [f for f in os.listdir(subdir_path) if f.endswith('.parquet')]
                
                for parquet_file in parquet_files[:2]:  # Limit to first 2 files for speed
                    try:
                        file_path = os.path.join(subdir_path, parquet_file)
                        logger.info(f"Loading {file_path}")
                        df = pd.read_parquet(file_path)
                        
                        # Extract text from different possible columns
                        for col in ['text', 'abstract', 'article', 'content']:
                            if col in df.columns:
                                # Ensure all texts are strings and filter out non-string values
                                file_texts = df[col].dropna().astype(str).tolist()
                                # Filter out empty strings and non-meaningful texts
                                file_texts = [text for text in file_texts if text and len(text.strip()) > 10]
                                texts.extend(file_texts)
                                logger.info(f"Added {len(file_texts)} texts from column '{col}'")
                                break
                        
                        # Also try combining title and abstract if available
                        if 'title' in df.columns and 'abstract' in df.columns:
                            combined_texts = (df['title'].fillna('').astype(str) + ' ' + df['abstract'].fillna('').astype(str)).str.strip()
                            combined_texts = [text for text in combined_texts.tolist() if text and len(text.strip()) > 10]
                            texts.extend(combined_texts)
                            logger.info(f"Added {len(combined_texts)} combined title+abstract texts")
                        
                        if max_samples and len(texts) >= max_samples:
                            texts = texts[:max_samples]
                            break
                            
                    except Exception as e:
                        logger.warning(f"Failed to load {parquet_file}: {str(e)}")
                        
                if max_samples and len(texts) >= max_samples:
                    break
        
        return texts

def main():
    """Main function to run pretraining."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Pretrain BERT-like models on medical data")
    parser.add_argument("--medical_corpus_dir", type=str, default=None,
                       help="Directory containing medical text files")
    parser.add_argument("--config", type=str, default="../configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--use_huggingface", action="store_true", default=True,
                       help="Use Hugging Face datasets for pretraining")
    parser.add_argument("--hf_dataset", type=str, default="ccdv/pubmed-summarization",
                       help="Hugging Face dataset name")
    parser.add_argument("--max_samples", type=int, default=10000,
                       help="Maximum number of samples for pretraining")
    
    args = parser.parse_args()
    
    # Initialize pretrainer
    pretrainer = MedicalPretrainer(args.config)
    
    # Pretrain all models
    pretrained_models = pretrainer.pretrain_all_models(
        medical_corpus_dir=args.medical_corpus_dir,
        use_huggingface=args.use_huggingface,
        hf_dataset=args.hf_dataset,
        max_samples=args.max_samples
    )
    
    logger.info("Pretraining completed for all models:")
    for model_name, path in pretrained_models.items():
        logger.info(f"  {model_name}: {path}")

if __name__ == "__main__":
    main()