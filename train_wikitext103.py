import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Config, GPT2Tokenizer
from gpt2_with_kl_penalty import GPT2LMHeadModel
import numpy as np
import os
import json
from tqdm import tqdm
import argparse
from datasets import load_dataset
import logging
import time
from datetime import datetime, timedelta
import pickle

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WikiText103Dataset(Dataset):
    """Dataset for WikiText-103"""
    def __init__(self, texts, tokenizer, max_length=512, stride=256, cache_dir=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.encodings = []
        
        # Create cache filename based on parameters
        if cache_dir:
            cache_filename = f"wikitext_cache_{max_length}_{stride}_{len(texts)}.pkl"
            cache_path = os.path.join(cache_dir, cache_filename)
            
            # Try to load from cache
            if os.path.exists(cache_path):
                logger.info(f"Loading tokenized data from cache: {cache_path}")
                try:
                    with open(cache_path, 'rb') as f:
                        self.encodings = pickle.load(f)
                    logger.info(f"Loaded {len(self.encodings)} sequences from cache")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load cache: {e}")
        
        logger.info(f"Processing {len(texts)} texts with max_length={max_length}, stride={stride}")
        
        for i, text in enumerate(tqdm(texts, desc="Tokenizing texts")):
            # Skip empty texts
            if not text.strip():
                continue
                
            # Tokenize the text
            tokenized = tokenizer(
                text,
                truncation=False,
                return_tensors='pt'
            )
            
            input_ids = tokenized['input_ids'].squeeze()
            
            # Handle case where input_ids becomes 0-dimensional (empty text)
            if input_ids.dim() == 0:
                continue
                
            # Skip texts that are too short
            if len(input_ids) < max_length:
                continue
            
            # Create overlapping sequences
            for j in range(0, len(input_ids) - max_length + 1, stride):
                sequence = input_ids[j:j + max_length]
                
                # Create attention mask
                attention_mask = torch.ones_like(sequence)
                
                self.encodings.append({
                    'input_ids': sequence,
                    'attention_mask': attention_mask
                })
        
        logger.info(f"Created {len(self.encodings)} sequences")
        
        # Save to cache if cache_dir is provided
        if cache_dir and len(self.encodings) > 0:
            os.makedirs(cache_dir, exist_ok=True)
            cache_filename = f"wikitext_cache_{max_length}_{stride}_{len(texts)}.pkl"
            cache_path = os.path.join(cache_dir, cache_filename)
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(self.encodings, f)
                logger.info(f"Saved tokenized data to cache: {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
    
    def __len__(self):
        return len(self.encodings)
    
    def __getitem__(self, idx):
        return self.encodings[idx]

def load_wikitext103_data(split='train'):
    """Load WikiText-103 dataset with proper text concatenation"""
    logger.info(f"Loading WikiText-103 {split} split...")
    
    try:
        # Load dataset from HuggingFace
        dataset = load_dataset("wikitext", "wikitext-103-v1", split=split)
    except Exception as e:
        logger.error(f"Failed to load WikiText-103 dataset: {e}")
        logger.error("Please ensure you have internet connection and the datasets library is properly installed.")
        raise RuntimeError(f"Could not load WikiText-103 dataset: {e}")
    
    # Process texts properly - concatenate related texts
    texts = []
    current_text = ""
    
    for item in dataset:
        text = item['text'].strip()
        
        # Skip empty lines
        if not text:
            continue
            
        # If it's a header (starts with =), start a new text
        if text.startswith('='):
            # Save the previous text if it's not empty
            if current_text.strip():
                texts.append(current_text.strip())
            # Start new text with the header
            current_text = text + "\n"
        else:
            # Add to current text
            current_text += text + "\n"
    
    # Add the last text if it's not empty
    if current_text.strip():
        texts.append(current_text.strip())
    
    # Filter out texts that are too short (less than 50 characters)
    texts = [text for text in texts if len(text) >= 50]
    
    if len(texts) == 0:
        raise ValueError(f"No valid texts found in {split} split. Check data filtering criteria.")
    
    logger.info(f"Loaded {len(texts)} valid texts from {split} split")
    logger.info(f"Average text length: {np.mean([len(t) for t in texts]):.1f} characters")
    logger.info(f"Text length range: {min([len(t) for t in texts])} - {max([len(t) for t in texts])} characters")
    
    return texts

def format_time(seconds):
    """Format seconds into human readable time"""
    return str(timedelta(seconds=int(seconds)))

def train_model_on_wikitext103(args):
    """Train the GPT-2 model with KL divergence penalty on WikiText-103"""
    
    # Configuration
    config = GPT2Config(
        vocab_size=50257,
        n_positions=args.max_length,
        n_embd=args.hidden_size,
        n_layer=args.num_layers,
        n_head=args.num_heads,
        activation_function="gelu",
        resid_pdrop=args.dropout,
        embd_pdrop=args.dropout,
        attn_pdrop=args.dropout,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        scale_attn_weights=True,
        use_cache=True,
    )
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load data
    train_texts = load_wikitext103_data('train')
    val_texts = load_wikitext103_data('validation')
    
    # Create cache directory
    cache_dir = os.path.join(args.output_dir, 'cache')
    
    # Create datasets
    train_dataset = WikiText103Dataset(
        train_texts, 
        tokenizer, 
        max_length=args.max_length,
        stride=args.stride,
        cache_dir=cache_dir
    )
    val_dataset = WikiText103Dataset(
        val_texts, 
        tokenizer, 
        max_length=args.max_length,
        stride=args.stride,
        cache_dir=cache_dir
    )
    
    # Check if datasets are empty
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty! Check your data loading and filtering.")
    
    if len(val_dataset) == 0:
        logger.warning("Validation dataset is empty! This might cause issues. Consider:")
        logger.warning("1. Reducing max_length parameter")
        logger.warning("2. Reducing stride parameter") 
        logger.warning("3. Checking if validation texts are too short")
        # Create a minimal validation dataset from training data
        logger.info("Creating minimal validation dataset from training data...")
        val_dataset = WikiText103Dataset(
            val_texts[:10] if val_texts else train_texts[:10],  # Use first 10 texts
            tokenizer,
            max_length=args.max_length,
            stride=args.stride,
            cache_dir=cache_dir
        )
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.num_workers
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers
    )
    
    logger.info(f"Training dataset: {len(train_dataset)} sequences")
    logger.info(f"Validation dataset: {len(val_dataset)} sequences")
    
    # Initialize model
    model = GPT2LMHeadModel(config, kl_weight=args.kl_weight)
    
    # Move to device
    device = torch.device(args.device)
    model = model.to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.num_epochs
    )
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    # Calculate total steps for progress tracking
    total_train_steps = len(train_dataloader) * args.num_epochs
    total_val_steps = len(val_dataloader) * args.num_epochs
    
    logger.info(f"Starting training for {args.num_epochs} epochs...")
    logger.info(f"KL weight: {args.kl_weight}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Total training steps: {total_train_steps}")
    logger.info(f"Total validation steps: {total_val_steps}")
    
    # Training start time
    training_start_time = time.time()
    
    for epoch in range(args.num_epochs):
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        total_train_loss = 0
        num_train_batches = 0
        
        # Create progress bar for training
        train_pbar = tqdm(
            train_dataloader, 
            desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]",
            leave=False
        )
        
        for batch_idx, batch in enumerate(train_pbar):
            batch_start_time = time.time()
            
            optimizer.zero_grad()
            
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )
            
            loss = outputs.loss
            total_train_loss += loss.item()
            num_train_batches += 1
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (only if gradients exist)
            if any(p.grad is not None for p in model.parameters()):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            
            optimizer.step()
            
            # Calculate progress and time estimates
            current_step = epoch * len(train_dataloader) + batch_idx + 1
            elapsed_time = time.time() - training_start_time
            avg_time_per_step = elapsed_time / current_step
            remaining_steps = total_train_steps - current_step
            estimated_remaining_time = remaining_steps * avg_time_per_step
            
            # Update progress bar with detailed info
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_train_loss/num_train_batches:.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.6f}',
                'ETA': format_time(estimated_remaining_time)
            })
            
            # Clear cache periodically to prevent memory buildup
            if batch_idx % 100 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        avg_train_loss = total_train_loss / num_train_batches
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        total_val_loss = 0
        num_val_batches = 0
        
        # Only run validation if we have validation data
        if len(val_dataloader) > 0:
            # Create progress bar for validation
            val_pbar = tqdm(
                val_dataloader, 
                desc=f"Epoch {epoch+1}/{args.num_epochs} [Val]",
                leave=False
            )
            
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_pbar):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids
                    )
                    
                    loss = outputs.loss
                    total_val_loss += loss.item()
                    num_val_batches += 1
                    
                    val_pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'avg_loss': f'{total_val_loss/num_val_batches:.4f}'
                    })
            
            avg_val_loss = total_val_loss / num_val_batches
        else:
            avg_val_loss = float('inf')  # No validation data
            logger.warning("No validation data available, skipping validation")
        
        val_losses.append(avg_val_loss)
        
        # Update learning rate
        scheduler.step()
        
        # Calculate epoch timing
        epoch_time = time.time() - epoch_start_time
        total_time = time.time() - training_start_time
        avg_epoch_time = total_time / (epoch + 1)
        remaining_epochs = args.num_epochs - (epoch + 1)
        estimated_total_time = avg_epoch_time * remaining_epochs
        
        # Log metrics with timing information
        logger.info(f"Epoch {epoch+1}/{args.num_epochs}")
        logger.info(f"  Train Loss: {avg_train_loss:.4f}")
        if len(val_dataloader) > 0:
            logger.info(f"  Val Loss: {avg_val_loss:.4f}")
        logger.info(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        logger.info(f"  Epoch Time: {format_time(epoch_time)}")
        logger.info(f"  Total Time: {format_time(total_time)}")
        logger.info(f"  Estimated Time Remaining: {format_time(estimated_total_time)}")
        
        # Save best model (only if we have validation data)
        if len(val_dataloader) > 0 and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if args.save_model:
                save_path = os.path.join(args.output_dir, 'best_model.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'config': config,
                    'val_loss': best_val_loss,
                    'kl_weight': args.kl_weight
                }, save_path)
                logger.info(f"Saved best model to {save_path}")
        
        # Save checkpoint
        if args.save_model and (epoch + 1) % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'config': config,
                'kl_weight': args.kl_weight
            }, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    # Final timing summary
    total_training_time = time.time() - training_start_time
    logger.info(f"Training completed in {format_time(total_training_time)}!")
    if len(val_dataloader) > 0:
        logger.info(f"Best validation loss: {best_val_loss:.4f}")
    
    # Save final model
    if args.save_model:
        final_path = os.path.join(args.output_dir, 'final_model.pt')
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'kl_weight': args.kl_weight
        }, final_path)
        logger.info(f"Saved final model to {final_path}")
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss if len(val_dataloader) > 0 else None,
        'kl_weight': args.kl_weight,
        'config': config.to_dict(),
        'total_training_time': total_training_time,
        'training_start_time': datetime.fromtimestamp(training_start_time).isoformat(),
        'train_dataset_size': len(train_dataset),
        'val_dataset_size': len(val_dataset)
    }
    
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    return model, train_losses, val_losses

def analyze_model_distribution(model, tokenizer, device, sample_texts):
    """Analyze the model's output distribution"""
    model.eval()
    
    logger.info("Analyzing model distribution...")
    
    with torch.no_grad():
        total_entropy = 0
        total_max_prob = 0
        num_samples = 0
        
        for text in sample_texts:
            # Tokenize
            inputs = tokenizer(
                text, 
                return_tensors='pt',
                truncation=True,
                max_length=128
            ).to(device)
            
            # Get model outputs
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Calculate probabilities
            probs = torch.softmax(logits, dim=-1)
            
            # Calculate entropy
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            avg_entropy = torch.mean(entropy).item()
            
            # Calculate max probability
            max_probs = torch.max(probs, dim=-1)[0]
            avg_max_prob = torch.mean(max_probs).item()
            
            total_entropy += avg_entropy
            total_max_prob += avg_max_prob
            num_samples += 1
        
        avg_entropy = total_entropy / num_samples
        avg_max_prob = total_max_prob / num_samples
        
        logger.info(f"Average entropy: {avg_entropy:.4f}")
        logger.info(f"Average max probability: {avg_max_prob:.4f}")
        logger.info(f"Uniform entropy: {np.log(model.config.vocab_size):.4f}")
        logger.info(f"Entropy difference from uniform: {np.log(model.config.vocab_size) - avg_entropy:.4f}")

def main():
    parser = argparse.ArgumentParser(description='Train GPT-2 with KL divergence on WikiText-103')
    
    # Model parameters
    parser.add_argument('--hidden_size', type=int, default=768, help='Hidden size')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of layers')
    parser.add_argument('--num_heads', type=int, default=12, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Max gradient norm')
    
    # Data parameters
    parser.add_argument('--max_length', type=int, default=512, help='Maximum sequence length')
    parser.add_argument('--stride', type=int, default=256, help='Stride for overlapping sequences')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    
    # KL divergence parameters
    parser.add_argument('--kl_weight', type=float, default=0.1, help='KL divergence weight')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--save_model', action='store_true', help='Save model checkpoints')
    parser.add_argument('--save_every', type=int, default=5, help='Save model every N epochs')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', 
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    if args.num_epochs <= 0:
        raise ValueError("Number of epochs must be positive")
    if args.max_length <= 0:
        raise ValueError("Max length must be positive")
    if args.stride <= 0:
        raise ValueError("Stride must be positive")
    if args.kl_weight < 0:
        raise ValueError("KL weight must be non-negative")
    if args.dropout < 0 or args.dropout > 1:
        raise ValueError("Dropout must be between 0 and 1")
    if args.max_grad_norm <= 0:
        raise ValueError("Max gradient norm must be positive")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Train the model
    model, train_losses, val_losses = train_model_on_wikitext103(args)
    
    # Analyze the model
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing enables computers to understand human language."
    ]
    
    analyze_model_distribution(model, tokenizer, args.device, sample_texts)

if __name__ == "__main__":
    main() 
