#!/usr/bin/env python3
"""
Text generation script for trained GPT-2 model with KL divergence penalty
"""

import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer, GPT2Config
from gpt2_with_kl_penalty import GPT2LMHeadModel
import argparse
import json
import os
from typing import List, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextGenerator:
    """Text generator for trained GPT-2 model"""
    
    def __init__(self, model_path: str, device: str = 'auto'):
        """
        Initialize the text generator
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() and device != 'cpu' else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load the model checkpoint
        self.load_model(model_path)
        
        # Initialize tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info(f"Model loaded successfully!")
        logger.info(f"Vocabulary size: {self.config.vocab_size}")
        logger.info(f"KL weight used during training: {self.kl_weight}")
    
    def load_model(self, model_path: str):
        """Load the trained model from checkpoint"""
        logger.info(f"Loading model from: {model_path}")
        
        # Load checkpoint with proper handling for PyTorch 2.6 security
        try:
            # First try with weights_only=False (trusted checkpoint)
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            logger.info("Successfully loaded checkpoint with weights_only=False")
        except Exception as e:
            logger.warning(f"Failed to load with weights_only=False: {e}")
            logger.info("Trying with weights_only=True and safe globals...")
            
            # Add safe globals for transformers config classes
            import torch.serialization
            from transformers.models.gpt2.configuration_gpt2 import GPT2Config
            from transformers.configuration_utils import PretrainedConfig
            
            # Add the actual classes, not strings
            torch.serialization.add_safe_globals([GPT2Config, PretrainedConfig])
            
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
                logger.info("Successfully loaded checkpoint with weights_only=True")
            except Exception as e2:
                logger.error(f"Failed to load checkpoint: {e2}")
                raise RuntimeError(f"Could not load model checkpoint: {e2}")
        
        # Extract configuration
        if 'config' in checkpoint:
            self.config = checkpoint['config']
            logger.info("Loaded config from checkpoint")
        else:
            # Fallback to default config
            self.config = GPT2Config(
                vocab_size=50257,
                n_positions=512,
                n_embd=768,
                n_layer=6,
                n_head=12
            )
            logger.warning("No config found in checkpoint, using default config")
        
        # Extract KL weight
        self.kl_weight = checkpoint.get('kl_weight', 0.0)
        logger.info(f"KL weight from checkpoint: {self.kl_weight}")
        
        # Initialize model
        try:
            self.model = GPT2LMHeadModel(self.config, kl_weight=self.kl_weight)
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise RuntimeError(f"Model initialization failed: {e}")
        
        # Load state dict
        try:
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                logger.info("Loaded model_state_dict from checkpoint")
            else:
                self.model.load_state_dict(checkpoint)
        except Exception as e:
            logger.error(f"Failed to load model state dict: {e}")
            raise RuntimeError(f"Model state dict loading failed: {e}")
        
        # Ensure model is on the correct device
        self.model = self.model.to(self.device)
        logger.info(f"Model moved to device: {self.device}")
        
        # Set model to evaluation mode
        self.model.eval()
        logger.info("Model set to evaluation mode")
        
        logger.info(f"Model loaded with {sum(p.numel() for p in self.model.parameters()):,} parameters")
    
    def generate_text(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3
    ) -> List[str]:
        """
        Generate text from a prompt using manual generation
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            do_sample: Whether to use sampling (True) or greedy decoding (False)
            num_return_sequences: Number of sequences to generate
            repetition_penalty: Penalty for repetition
            no_repeat_ngram_size: Size of n-grams to avoid repeating
            
        Returns:
            List of generated text sequences
        """
        # Tokenize the prompt
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=512
        ).to(self.device)
        
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        
        generated_texts = []
        
        for _ in range(num_return_sequences):
            # Initialize with input tokens
            current_ids = input_ids.clone()
            current_attention_mask = attention_mask.clone()
            
            # Generate tokens one by one
            for _ in range(max_length - input_ids.shape[1]):
                # Get model outputs
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=current_ids,
                        attention_mask=current_attention_mask
                    )
                
                # Get logits for the last token
                next_token_logits = outputs.logits[:, -1, :]
                
                # Apply repetition penalty
                if repetition_penalty != 1.0:
                    for i in range(current_ids.shape[0]):
                        # Use tensor operations instead of list conversion
                        unique_tokens = torch.unique(current_ids[i])
                        for token in unique_tokens:
                            if token < next_token_logits.shape[-1]:
                                next_token_logits[i, token] /= repetition_penalty
                
                # Apply no_repeat_ngram_size
                if no_repeat_ngram_size > 0:
                    for i in range(current_ids.shape[0]):
                        ngrams = set()
                        input_list = current_ids[i].tolist()
                        for j in range(len(input_list) - no_repeat_ngram_size + 1):
                            ngram = tuple(input_list[j:j + no_repeat_ngram_size])
                            ngrams.add(ngram)
                        
                        banned_tokens = set()
                        for ngram in ngrams:
                            if len(ngram) == no_repeat_ngram_size:
                                banned_tokens.add(ngram[-1])
                        
                        for banned_token in banned_tokens:
                            if banned_token in next_token_logits[i]:
                                next_token_logits[i][banned_token] = float('-inf')
                
                # Apply temperature
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k, dim=-1)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(1, top_k_indices, top_k_logits)
                
                # Apply top-p (nucleus) sampling
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Shift the indices to the right to keep also the first token above the threshold
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    for i in range(next_token_logits.shape[0]):
                        indices_to_remove = sorted_indices[i][sorted_indices_to_remove[i]]
                        next_token_logits[i][indices_to_remove] = float('-inf')
                    
                    # Safety check: if all logits are -inf, reset to uniform distribution
                    if torch.all(next_token_logits == float('-inf')):
                        logger.warning("All logits are -inf after top-p filtering, using uniform distribution")
                        next_token_logits = torch.zeros_like(next_token_logits)
                
                # Sample or greedy decode
                if do_sample:
                    probs = torch.softmax(next_token_logits, dim=-1)
                    
                    # Safety check: if all probabilities are zero, use uniform distribution
                    if torch.all(probs == 0):
                        logger.warning("All probabilities are zero, using uniform distribution")
                        probs = torch.ones_like(probs) / probs.size(-1)
                    
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append the new token
                current_ids = torch.cat([current_ids, next_token], dim=-1)
                current_attention_mask = torch.cat([
                    current_attention_mask, 
                    torch.ones((current_attention_mask.shape[0], 1), device=self.device)
                ], dim=-1)
                
                # Stop if we generate EOS token
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
            
            # Decode the generated sequence
            generated_tokens = current_ids[0, input_ids.shape[1]:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def analyze_generation_parameters(self, prompt: str, num_samples: int = 10):
        """Analyze how different generation parameters affect output"""
        logger.info(f"Analyzing generation parameters with prompt: '{prompt}'")
        
        # Test different temperatures
        temperatures = [0.5, 0.8, 1.0, 1.2, 1.5]
        logger.info("\n=== Temperature Analysis ===")
        for temp in temperatures:
            texts = self.generate_text(
                prompt, 
                max_length=50, 
                temperature=temp, 
                num_return_sequences=num_samples
            )
            logger.info(f"Temperature {temp}:")
            for i, text in enumerate(texts[:3]):  # Show first 3
                logger.info(f"  {i+1}. {text}")
        
        # Test different top_k values
        top_k_values = [10, 20, 50, 100]
        logger.info("\n=== Top-K Analysis ===")
        for top_k in top_k_values:
            texts = self.generate_text(
                prompt, 
                max_length=50, 
                top_k=top_k, 
                num_return_sequences=num_samples
            )
            logger.info(f"Top-K {top_k}:")
            for i, text in enumerate(texts[:3]):  # Show first 3
                logger.info(f"  {i+1}. {text}")
        
        # Test different top_p values
        top_p_values = [0.7, 0.8, 0.9, 0.95]
        logger.info("\n=== Top-P Analysis ===")
        for top_p in top_p_values:
            texts = self.generate_text(
                prompt, 
                max_length=50, 
                top_p=top_p, 
                num_return_sequences=num_samples
            )
            logger.info(f"Top-P {top_p}:")
            for i, text in enumerate(texts[:3]):  # Show first 3
                logger.info(f"  {i+1}. {text}")
    
    def interactive_generation(self):
        """Interactive text generation mode"""
        logger.info("Entering interactive generation mode...")
        logger.info("Type 'quit' to exit, 'help' for commands")
        
        while True:
            try:
                prompt = input("\nEnter prompt: ").strip()
                
                if prompt.lower() == 'quit':
                    break
                elif prompt.lower() == 'help':
                    print("Commands:")
                    print("  quit - Exit the program")
                    print("  help - Show this help")
                    print("  analyze - Analyze generation parameters")
                    print("  params - Show current generation parameters")
                    continue
                elif prompt.lower() == 'analyze':
                    test_prompt = input("Enter test prompt for analysis: ").strip()
                    if test_prompt:
                        self.analyze_generation_parameters(test_prompt)
                    continue
                elif prompt.lower() == 'params':
                    print("Current generation parameters:")
                    print("  max_length: 100")
                    print("  temperature: 1.0")
                    print("  top_k: 50")
                    print("  top_p: 0.9")
                    continue
                
                if not prompt:
                    continue
                
                # Generate text
                generated_texts = self.generate_text(prompt)
                
                print(f"\nGenerated text:")
                for i, text in enumerate(generated_texts):
                    print(f"{i+1}. {text}")
                    
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                logger.error(f"Error during generation: {e}")

def main():
    parser = argparse.ArgumentParser(description='Generate text with trained GPT-2 model')
    
    # Model parameters
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to the trained model checkpoint')
    
    # Generation parameters
    parser.add_argument('--prompt', type=str, default='', 
                       help='Text prompt for generation')
    parser.add_argument('--max_length', type=int, default=100, 
                       help='Maximum length of generated text')
    parser.add_argument('--temperature', type=float, default=1.0, 
                       help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50, 
                       help='Top-k sampling parameter')
    parser.add_argument('--top_p', type=float, default=0.9, 
                       help='Top-p (nucleus) sampling parameter')
    parser.add_argument('--num_sequences', type=int, default=1, 
                       help='Number of sequences to generate')
    parser.add_argument('--repetition_penalty', type=float, default=1.0, 
                       help='Repetition penalty')
    parser.add_argument('--no_repeat_ngram_size', type=int, default=3, 
                       help='Size of n-grams to avoid repeating')
    
    # Mode parameters
    parser.add_argument('--interactive', action='store_true', 
                       help='Run in interactive mode')
    parser.add_argument('--analyze', action='store_true', 
                       help='Analyze generation parameters')
    parser.add_argument('--device', type=str, default='auto', 
                       help='Device to use (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.temperature <= 0:
        raise ValueError("Temperature must be positive")
    if args.top_p < 0 or args.top_p > 1:
        raise ValueError("top_p must be between 0 and 1")
    if args.top_k < 0:
        raise ValueError("top_k must be non-negative")
    if args.max_length <= 0:
        raise ValueError("Max length must be positive")
    if args.num_sequences <= 0:
        raise ValueError("Number of sequences must be positive")
    if args.repetition_penalty <= 0:
        raise ValueError("Repetition penalty must be positive")
    if args.no_repeat_ngram_size < 0:
        raise ValueError("No repeat ngram size must be non-negative")
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        logger.error(f"Model file not found: {args.model_path}")
        return
    
    # Initialize generator
    generator = TextGenerator(args.model_path, device=args.device)
    
    if args.interactive:
        # Interactive mode
        generator.interactive_generation()
    elif args.analyze:
        # Analysis mode
        test_prompt = args.prompt if args.prompt else "The quick brown fox"
        generator.analyze_generation_parameters(test_prompt)
    else:
        # Single generation mode
        if not args.prompt:
            logger.error("Please provide a prompt with --prompt or use --interactive mode")
            return
        
        logger.info(f"Generating text with prompt: '{args.prompt}'")
        generated_texts = generator.generate_text(
            prompt=args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            num_return_sequences=args.num_sequences,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size
        )
        
        print(f"\nGenerated text:")
        for i, text in enumerate(generated_texts):
            print(f"{i+1}. {text}")

if __name__ == "__main__":
    main() 
