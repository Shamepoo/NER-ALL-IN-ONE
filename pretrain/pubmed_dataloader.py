import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
import logging
from typing import List, Optional, Iterator
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PubMedDataset(Dataset):
    """PyTorch Dataset for PubMed summarization data."""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
        }

class PubMedDataLoader:
    """DataLoader for PubMed summarization dataset from HuggingFace."""
    
    def __init__(self, 
                 tokenizer_name: str = "bert-base-uncased",
                 max_length: int = 512,
                 max_samples: Optional[int] = None):
        self.tokenizer_name = tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.max_samples = max_samples
        
    def load_pubmed_data(self) -> List[str]:
        """Load PubMed summarization dataset from HuggingFace."""
        logger.info("Loading ccdv/pubmed-summarization dataset...")
        
        try:
            # Load dataset with streaming for memory efficiency
            dataset = load_dataset("ccdv/pubmed-summarization", streaming=True)
            train_data = dataset['train']
            
            texts = []
            count = 0
            
            for example in train_data:
                # Combine title and abstract for richer pretraining data
                if 'article' in example and 'abstract' in example:
                    # Use article content if available
                    text = example['article']
                    if example['abstract']:
                        text = f"{example['abstract']} {text}"
                elif 'abstract' in example:
                    text = example['abstract']
                else:
                    continue
                    
                if text and len(text.strip()) > 50:  # Filter very short texts
                    texts.append(text.strip())
                    count += 1
                    
                if self.max_samples and count >= self.max_samples:
                    break
                    
                # Log progress every 1000 samples
                if count % 1000 == 0:
                    logger.info(f"Loaded {count} texts...")
            
            logger.info(f"Successfully loaded {len(texts)} texts from PubMed dataset")
            return texts
            
        except Exception as e:
            logger.error(f"Failed to load PubMed dataset: {str(e)}")
            return []
    
    def create_dataloader(self, 
                         batch_size: int = 8, 
                         shuffle: bool = True,
                         num_workers: int = 2) -> DataLoader:
        """Create PyTorch DataLoader for PubMed data."""
        texts = self.load_pubmed_data()
        
        if not texts:
            raise ValueError("No texts loaded from PubMed dataset")
        
        # Shuffle texts if requested
        if shuffle:
            random.shuffle(texts)
        
        # Create dataset
        dataset = PubMedDataset(texts, self.tokenizer, self.max_length)
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        logger.info(f"Created DataLoader with {len(dataset)} samples, batch_size={batch_size}")
        return dataloader
    
    def get_sample_texts(self, num_samples: int = 5) -> List[str]:
        """Get sample texts for inspection."""
        texts = self.load_pubmed_data()
        return texts[:num_samples] if texts else []

def main():
    """Example usage of PubMedDataLoader."""
    # Initialize dataloader
    dataloader_creator = PubMedDataLoader(
        tokenizer_name="bert-base-uncased",
        max_length=512,
        max_samples=1000  # Load first 1000 samples for testing
    )
    
    # Get sample texts
    sample_texts = dataloader_creator.get_sample_texts(3)
    logger.info("Sample texts:")
    for i, text in enumerate(sample_texts):
        logger.info(f"Sample {i+1}: {text[:200]}...")
    
    # Create dataloader
    try:
        dataloader = dataloader_creator.create_dataloader(
            batch_size=4,
            shuffle=True
        )
        
        # Test dataloader
        logger.info("Testing dataloader...")
        for batch_idx, batch in enumerate(dataloader):
            logger.info(f"Batch {batch_idx + 1}:")
            logger.info(f"  Input IDs shape: {batch['input_ids'].shape}")
            logger.info(f"  Attention mask shape: {batch['attention_mask'].shape}")
            
            if batch_idx >= 2:  # Only test first 3 batches
                break
                
        logger.info("DataLoader test completed successfully!")
        
    except Exception as e:
        logger.error(f"Error creating dataloader: {str(e)}")

if __name__ == "__main__":
    main()