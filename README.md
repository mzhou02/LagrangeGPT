# GPT-2 Training with KL Divergence Penalty on WikiText-103

Train GPT-2 on WikiText-103 with an optional Lagrangian KL-divergence regulariser that gently nudges outputs toward a uniform distribution—boosting training stability and reducing overconfidence.

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Training

Train a small model with KL divergence penalty:

```bash
python train_wikitext103.py \
    --num_layers 4 \
    --hidden_size 512 \
    --num_heads 8 \
    --batch_size 4 \
    --num_epochs 3 \
    --kl_weight 0.1 \
    --output_dir ./output \
    --save_model
```

### Comparison Training

Train the same model without KL penalty for comparison:

```bash
python train_wikitext103.py \
    --num_layers 4 \
    --hidden_size 512 \
    --num_heads 8 \
    --batch_size 4 \
    --num_epochs 3 \
    --kl_weight 0.0 \
    --output_dir ./output_no_kl \
    --save_model
```

### Full Training

Train a larger model with recommended parameters:

```bash
python train_wikitext103.py \
    --num_layers 6 \
    --hidden_size 768 \
    --num_heads 12 \
    --batch_size 8 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --kl_weight 0.1 \
    --output_dir ./output_full \
    --save_model \
    --save_every 2
```

### Generate Text

Use generate_text.py for text generation

```bash
python generate_text.py \
    --model_path checkpoints/kl-gpt2/epoch3.pt \
    --prompt "Once upon a time" \
    --max_length 120 \
    --temperature 1.0 \
    --top_k 50 \
    --top_p 0.9 \
    --num_sequences 3
```

## Command Line Arguments

### Model Parameters
- `--hidden_size`: Hidden dimension size (default: 768)
- `--num_layers`: Number of transformer layers (default: 6)
- `--num_heads`: Number of attention heads (default: 12)
- `--dropout`: Dropout rate (default: 0.1)

### Training Parameters
- `--batch_size`: Batch size (default: 8)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--weight_decay`: Weight decay (default: 0.01)
- `--num_epochs`: Number of training epochs (default: 10)
- `--max_grad_norm`: Maximum gradient norm for clipping (default: 1.0)

### Data Parameters
- `--max_length`: Maximum sequence length (default: 512)
- `--stride`: Stride for overlapping sequences (default: 256)
- `--num_workers`: Number of data loader workers (default: 4)

### KL Divergence Parameters
- `--kl_weight`: Weight for KL divergence penalty (default: 0.1)
  - `0.0`: No penalty (standard training)
  - `0.1`: Moderate penalty (recommended)
  - `0.5`: Strong penalty (experimental)

### Output Parameters
- `--output_dir`: Output directory for saving models (default: ./output)
- `--save_model`: Save model checkpoints
- `--save_every`: Save model every N epochs (default: 5)

### Device
- `--device`: Device to use (default: cuda if available, else cpu)


## Output Files

The training script creates several output files:

- `best_model.pt`: Best model based on validation loss
- `final_model.pt`: Final model after all epochs
- `checkpoint_epoch_N.pt`: Periodic checkpoints
- `training_history.json`: Training metrics and configuration
