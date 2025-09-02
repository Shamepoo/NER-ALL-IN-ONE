import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import yaml
import argparse
import json
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalNERInference:
    """Inference class for medical NER models."""
    
    def __init__(self, model_path: str, config_path: str = "configs/config.yaml"):
        """
        Initialize the inference pipeline.
        
        Args:
            model_path: Path to trained model
            config_path: Path to configuration file
        """
        self.model_path = model_path
        
        # Load configuration
        try:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found at {config_path}, using default labels")
            self.config = {
                'labels': ["O", "B-DISEASE", "I-DISEASE", "B-DRUG", "I-DRUG", 
                          "B-SYMPTOM", "I-SYMPTOM", "B-TREATMENT", "I-TREATMENT"]
            }
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()
        
        logger.info(f"Loaded model from {model_path}")
        logger.info(f"Using device: {self.device}")
    
    def _load_model(self):
        """Load the model and tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        
        # Create NER pipeline
        self.ner_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.device.type == "cuda" else -1,
            aggregation_strategy="simple"
        )
    
    def predict_text(self, text: str, return_confidence: bool = True) -> Dict:
        """
        Predict entities in a single text.
        
        Args:
            text: Input text for NER
            return_confidence: Whether to return confidence scores
            
        Returns:
            Dictionary with entities and optionally confidence scores
        """
        # Get raw predictions
        entities = self.ner_pipeline(text)
        
        # Format results
        formatted_entities = []
        for entity in entities:
            formatted_entity = {
                "text": entity["word"],
                "label": entity["entity_group"],
                "start": entity["start"],
                "end": entity["end"]
            }
            
            if return_confidence:
                formatted_entity["confidence"] = entity["score"]
            
            formatted_entities.append(formatted_entity)
        
        result = {
            "text": text,
            "entities": formatted_entities
        }
        
        return result
    
    def predict_batch(self, texts: List[str], return_confidence: bool = True) -> List[Dict]:
        """
        Predict entities in multiple texts.
        
        Args:
            texts: List of input texts
            return_confidence: Whether to return confidence scores
            
        Returns:
            List of dictionaries with entities for each text
        """
        results = []
        for text in texts:
            result = self.predict_text(text, return_confidence)
            results.append(result)
        
        return results
    
    def predict_and_highlight(self, text: str) -> str:
        """
        Predict entities and return text with highlighted entities.
        
        Args:
            text: Input text
            
        Returns:
            Text with entities highlighted using brackets and labels
        """
        result = self.predict_text(text, return_confidence=False)
        entities = result["entities"]
        
        # Sort entities by start position (reverse to avoid index shifting)
        entities.sort(key=lambda x: x["start"], reverse=True)
        
        highlighted_text = text
        
        for entity in entities:
            start = entity["start"]
            end = entity["end"]
            label = entity["label"]
            entity_text = entity["text"]
            
            # Replace entity with highlighted version
            highlighted = f"[{entity_text}]({label})"
            highlighted_text = highlighted_text[:start] + highlighted + highlighted_text[end:]
        
        return highlighted_text
    
    def extract_entity_types(self, text: str) -> Dict[str, List[str]]:
        """
        Extract entities grouped by their types.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with entity types as keys and lists of entity texts as values
        """
        result = self.predict_text(text, return_confidence=False)
        entities = result["entities"]
        
        entity_types = {}
        for entity in entities:
            entity_type = entity["label"]
            entity_text = entity["text"]
            
            if entity_type not in entity_types:
                entity_types[entity_type] = []
            
            if entity_text not in entity_types[entity_type]:
                entity_types[entity_type].append(entity_text)
        
        return entity_types

def main():
    """Main function for inference."""
    parser = argparse.ArgumentParser(description="Medical NER Inference")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--text", type=str,
                       help="Single text to analyze")
    parser.add_argument("--input_file", type=str,
                       help="File containing texts to analyze (one per line)")
    parser.add_argument("--output_file", type=str,
                       help="Output file for results (JSON format)")
    parser.add_argument("--highlight", action="store_true",
                       help="Return highlighted text instead of structured output")
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive mode")
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = MedicalNERInference(args.model_path, args.config)
    
    if args.interactive:
        # Interactive mode
        print("Medical NER Interactive Mode")
        print("Enter 'quit' to exit")
        print("-" * 50)
        
        while True:
            text = input("\nEnter medical text: ").strip()
            if text.lower() == 'quit':
                break
            
            if not text:
                continue
            
            if args.highlight:
                highlighted = inference.predict_and_highlight(text)
                print(f"\nHighlighted: {highlighted}")
            else:
                result = inference.predict_text(text)
                print(f"\nEntities found: {len(result['entities'])}")
                for entity in result['entities']:
                    print(f"  - {entity['text']} ({entity['label']}) "
                         f"[{entity['start']}:{entity['end']}] "
                         f"confidence: {entity.get('confidence', 'N/A')}")
                
                # Show entity types
                entity_types = inference.extract_entity_types(text)
                if entity_types:
                    print("\nEntity types:")
                    for entity_type, entities in entity_types.items():
                        print(f"  {entity_type}: {', '.join(entities)}")
    
    elif args.text:
        # Single text analysis
        if args.highlight:
            result = inference.predict_and_highlight(args.text)
            print(result)
        else:
            result = inference.predict_text(args.text)
            if args.output_file:
                with open(args.output_file, 'w') as f:
                    json.dump(result, f, indent=2)
            else:
                print(json.dumps(result, indent=2))
    
    elif args.input_file:
        # Batch processing
        with open(args.input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        if args.highlight:
            results = [inference.predict_and_highlight(text) for text in texts]
            if args.output_file:
                with open(args.output_file, 'w', encoding='utf-8') as f:
                    for result in results:
                        f.write(result + '\n')
            else:
                for result in results:
                    print(result)
        else:
            results = inference.predict_batch(texts)
            if args.output_file:
                with open(args.output_file, 'w') as f:
                    json.dump(results, f, indent=2)
            else:
                print(json.dumps(results, indent=2))
    
    else:
        print("Please provide either --text, --input_file, or use --interactive mode")

if __name__ == "__main__":
    main()