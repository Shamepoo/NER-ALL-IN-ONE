import os
import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer
from typing import List, Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalDataProcessor:
    """Processor for medical text data and NER annotations."""
    
    def __init__(self, tokenizer_name: str, max_length: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
    def load_medical_corpus(self, data_dir: str) -> List[str]:
        """Load medical text corpus for pretraining."""
        texts = []
        for file_name in os.listdir(data_dir):
            if file_name.endswith('.txt'):
                with open(os.path.join(data_dir, file_name), 'r', encoding='utf-8') as f:
                    texts.extend([line.strip() for line in f if line.strip()])
        
        logger.info(f"Loaded {len(texts)} texts from medical corpus")
        return texts
    
    def load_ner_data(self, data_path: str) -> Dict:
        """Load annotated NER data in CoNLL format."""
        sentences = []
        labels = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            sentence_tokens = []
            sentence_labels = []
            
            for line in f:
                line = line.strip()
                if not line:
                    if sentence_tokens:
                        sentences.append(sentence_tokens)
                        labels.append(sentence_labels)
                        sentence_tokens = []
                        sentence_labels = []
                else:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        sentence_tokens.append(parts[0])
                        sentence_labels.append(parts[1])
            
            # Add last sentence if exists
            if sentence_tokens:
                sentences.append(sentence_tokens)
                labels.append(sentence_labels)
        
        logger.info(f"Loaded {len(sentences)} sentences for NER")
        return {'sentences': sentences, 'labels': labels}
    
    def tokenize_and_align_labels(self, examples):
        """Tokenize text and align labels for NER."""
        tokenized_inputs = self.tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            padding="max_length",
            max_length=self.max_length,
        )
        
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    
    def prepare_pretraining_data(self, texts: List[str]) -> Dataset:
        """Prepare texts for masked language modeling."""
        dataset = Dataset.from_dict({"text": texts})
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
            )
        
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
        )
        
        return tokenized_dataset
    
    def load_huggingface_pretraining_data(self, dataset_name: str = "ccdv/pubmed-summarization", 
                                        subset: str = None, max_samples: Optional[int] = None) -> List[str]:
        """Load pretraining data from Hugging Face datasets."""
        logger.info(f"Loading pretraining dataset: {dataset_name}")
        
        try:
            if subset:
                dataset = load_dataset(dataset_name, subset, streaming=True if max_samples else False)
            else:
                dataset = load_dataset(dataset_name, streaming=True if max_samples else False)
            
            # Get the train split
            train_data = dataset['train']
            
            texts = []
            count = 0
            for example in train_data:
                # Extract text from different possible fields
                if 'text' in example:
                    texts.append(example['text'])
                elif 'abstract' in example:
                    texts.append(example['abstract'])
                elif 'title' in example and 'abstract' in example:
                    # Combine title and abstract for PubMed
                    text = f"{example['title']} {example['abstract']}"
                    texts.append(text)
                elif 'article' in example:
                    texts.append(example['article'])
                elif 'content' in example:
                    texts.append(example['content'])
                
                count += 1
                if max_samples and count >= max_samples:
                    break
            
            logger.info(f"Loaded {len(texts)} texts from {dataset_name}")
            return texts
            
        except Exception as e:
            logger.error(f"Failed to load dataset {dataset_name}: {str(e)}")
            logger.info("Falling back to local data loading...")
            return []
    
    def load_huggingface_ner_data(self, dataset_name: str = "tner/bc5cdr", 
                                subset: str = None) -> Dict:
        """Load NER data from Hugging Face datasets."""
        logger.info(f"Loading NER dataset: {dataset_name}")
        
        try:
            # Try loading without scripts first (for newer datasets)
            if subset:
                dataset = load_dataset(dataset_name, subset, trust_remote_code=False)
            else:
                dataset = load_dataset(dataset_name, trust_remote_code=False)
            
            # Combine all splits for processing
            all_tokens = []
            all_labels = []
            
            for split_name in dataset.keys():
                split_data = dataset[split_name]
                logger.info(f"Processing {split_name} split with {len(split_data)} examples")
                
                for example in split_data:
                    if 'tokens' in example and 'tags' in example:
                        all_tokens.append(example['tokens'])
                        all_labels.append(example['tags'])
                    elif 'tokens' in example and 'ner_tags' in example:
                        all_tokens.append(example['tokens'])
                        all_labels.append(example['ner_tags'])
            
            logger.info(f"Loaded {len(all_tokens)} sentences from {dataset_name}")
            return {'sentences': all_tokens, 'labels': all_labels}
            
        except Exception as e:
            logger.error(f"Failed to load dataset {dataset_name}: {str(e)}")
            # Try alternative datasets
            alternatives = ["ncbi_disease", "bc2gm_corpus", "jnlpba"]
            for alt in alternatives:
                try:
                    logger.info(f"Trying alternative dataset: {alt}")
                    alt_dataset = load_dataset(alt, trust_remote_code=False)
                    
                    all_tokens = []
                    all_labels = []
                    
                    for split_name in alt_dataset.keys():
                        split_data = alt_dataset[split_name]
                        for example in split_data:
                            if 'tokens' in example and 'ner_tags' in example:
                                all_tokens.append(example['tokens'])
                                all_labels.append(example['ner_tags'])
                    
                    if all_tokens:
                        logger.info(f"Successfully loaded {len(all_tokens)} sentences from {alt}")
                        return {'sentences': all_tokens, 'labels': all_labels}
                except:
                    continue
            
            return {'sentences': [], 'labels': []}
    
    def prepare_ner_dataset(self, sentences: List[List[str]], 
                          labels: List[List[str]], 
                          label_to_id: Dict[str, int]) -> Dataset:
        """Prepare NER dataset with proper tokenization."""
        # Convert labels to IDs
        label_ids = [[label_to_id[label] for label in sent_labels] 
                    for sent_labels in labels]
        
        dataset = Dataset.from_dict({
            "tokens": sentences,
            "ner_tags": label_ids
        })
        
        tokenized_dataset = dataset.map(
            self.tokenize_and_align_labels,
            batched=True,
        )
        
        return tokenized_dataset

def create_label_mappings(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create label to ID and ID to label mappings."""
    label_to_id = {label: i for i, label in enumerate(labels)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    return label_to_id, id_to_label

def split_dataset(dataset: Dataset, train_ratio: float = 0.8, 
                 val_ratio: float = 0.1) -> DatasetDict:
    """Split dataset into train/validation/test sets."""
    train_size = int(train_ratio * len(dataset))
    val_size = int(val_ratio * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset = dataset.select(range(train_size))
    val_dataset = dataset.select(range(train_size, train_size + val_size))
    test_dataset = dataset.select(range(train_size + val_size, len(dataset)))
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })