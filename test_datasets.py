#!/usr/bin/env python3
"""Test script to verify Hugging Face dataset loading functionality."""

import sys
import os
sys.path.append('.')

from utils.data_utils import MedicalDataProcessor

def test_pretraining_dataset():
    """Test loading pretraining dataset from Hugging Face."""
    print("Testing pretraining dataset loading...")
    
    processor = MedicalDataProcessor("bert-base-uncased", max_length=128)
    
    # Test with a small sample first
    texts = processor.load_huggingface_pretraining_data(
        dataset_name="ccdv/pubmed-summarization", 
        max_samples=5
    )
    
    if texts:
        print(f"✓ Successfully loaded {len(texts)} pretraining texts")
        print(f"Sample text: {texts[0][:200]}...")
        
        # Test tokenization
        dataset = processor.prepare_pretraining_data(texts)
        print(f"✓ Successfully prepared dataset with {len(dataset)} samples")
        return True
    else:
        print("✗ Failed to load pretraining texts")
        return False

def test_ner_dataset():
    """Test loading NER dataset from Hugging Face."""
    print("\nTesting NER dataset loading...")
    
    processor = MedicalDataProcessor("bert-base-uncased", max_length=128)
    
    # Test BC5CDR dataset
    ner_data = processor.load_huggingface_ner_data("tner/bc5cdr")
    
    if ner_data['sentences']:
        print(f"✓ Successfully loaded {len(ner_data['sentences'])} NER sentences")
        print(f"Sample sentence: {ner_data['sentences'][0]}")
        print(f"Sample labels: {ner_data['labels'][0]}")
        
        # Get unique labels
        all_labels = set()
        for label_seq in ner_data['labels']:
            if isinstance(label_seq[0], str):
                all_labels.update(label_seq)
            else:
                # Handle numeric labels - convert back to strings for display
                all_labels.update([str(l) for l in label_seq])
        
        print(f"✓ Found {len(all_labels)} unique labels: {sorted(all_labels)}")
        return True
    else:
        print("✗ Failed to load NER data")
        return False

def main():
    """Run all dataset tests."""
    print("="*50)
    print("TESTING HUGGING FACE DATASET INTEGRATION")
    print("="*50)
    
    success_count = 0
    total_tests = 2
    
    # Test pretraining dataset
    if test_pretraining_dataset():
        success_count += 1
    
    # Test NER dataset
    if test_ner_dataset():
        success_count += 1
    
    print("\n" + "="*50)
    print(f"RESULTS: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        print("🎉 All dataset loading tests passed!")
        return 0
    else:
        print("❌ Some tests failed. Check your internet connection and dataset availability.")
        return 1

if __name__ == "__main__":
    exit(main())