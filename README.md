# Physics LLM - Character-Level Transformer

A character-level language model trained on physics textbooks and scientific literature using transformer architecture with transfer learning.

## Overview

This project implements a lightweight transformer-based LLM trained exclusively on physics content:
- **14 Project Gutenberg physics/technical books** (Faraday, Maxwell, Planck, etc.)
- **15 arXiv physics papers** (classical mechanics, optics, computational physics)
- **Character-level tokenization** (170 character vocabulary)
- **Transfer learning** from previous training runs
- **PyTorch implementation** optimized for GPU training

## Features

- ✅ Character-level transformer with multi-head attention
- ✅ Warmup scheduler + cosine annealing learning rate decay
- ✅ Early stopping with patience mechanism
- ✅ Transfer learning for vocabulary size changes
- ✅ Dynamic checkpoint naming per dataset
- ✅ Interactive text generation with temperature/top-k sampling
- ✅ Training history visualization

## Quick Start

### 1. Download Training Data

```bash
# Download 14 physics/technical books from Project Gutenberg
python download_technical_books.py

# Download arXiv physics papers (optional)
python download_arxiv_and_openstax.py
```

### 2. Train the Model

```bash
python char-transformer-trainer.py
```

The script will:
- Auto-detect vocabulary from training data
- Load checkpoint if available (transfer learning)
- Train for up to 150 epochs with early stopping
- Save best model as `technical_corpus_model.pt`

### 3. Generate Text

```bash
python model-run.py
```

Interactive prompt to generate physics-related text:
```
Enter your prompt: The theory of
Generated text: The theory of electromagnetic fields describes...
```

## Architecture

### Model Configuration

```python
{
    'block_size': 128,           # Context window
    'embed_size': 256,           # Embedding dimension
    'num_heads': 8,              # Attention heads
    'num_layers': 4,             # Transformer blocks
    'ff_hidden': 512,            # FFN hidden layer
    'batch_size': 128,           # Training batch size
    'learning_rate': 1e-3,       # Initial learning rate
    'dropout': 0.1,              # Regularization
}
```

### Model Size

- **Parameters**: ~2.3M (2,327,210)
- **Training data**: ~5.3M tokens
- **Inference speed**: ~1-2ms per character on GPU

## Training Results

### Initial Training (technical_corpus.txt, 5M tokens)
- **Vocabulary**: 134 characters
- **Best val_loss**: 0.0118 (PPL: 1.01)
- **Convergence**: Epoch 15
- **Training time**: 8h 40m

### Transfer Learning (expanded corpus, 5.3M tokens)
- **Vocabulary**: 170 characters (16 new characters)
- **Transfer approach**: Load transformer blocks, reinitialize embeddings
- **Expected improvement**: ~5-10% better validation loss

## Dataset

### Books Included

**Electronics & Physics**
- Experimental Researches in Electricity (Faraday)
- Experimental Researches in Chemistry and Physics (Joule)

**Physics Textbooks**
- Physics (Willis E. Tower et al.)
- The New Physics and Its Evolution (Lucien Poincaré)
- The Logic of Modern Physics (P. W. Bridgman)
- James Clerk Maxwell and Modern Physics (Richard Glazebrook)
- A Treatise on Electricity and Magnetism (James Clerk Maxwell)

**Mathematics & Science**
- Popular Mathematics and Physics
- The Art of Scientific Investigation
- Elementary Principles of Statistical Mechanics (Gibbs)
- Treatise on Thermodynamics (Planck)
- The Wonders of Optics (Marion)
- A Treatise on Mechanics (Kater & Lardner)
- How it Works (Williams)

**arXiv Papers**
- 5 papers on classical physics
- 5 papers on optics
- 5 papers on computational physics

## Requirements

```
torch>=2.0.0
numpy
matplotlib
requests
```

Install: `pip install -r requirements.txt`

## Files

| File | Purpose |
|------|---------|
| `char-transformer-trainer.py` | Main training script |
| `model-run.py` | Interactive text generation |
| `download_technical_books.py` | Download Gutenberg books |
| `download_arxiv_and_openstax.py` | Download arXiv papers |
| `requirements.txt` | Python dependencies |

## Usage Examples

### Training

```bash
# Train on technical_corpus.txt
python char-transformer-trainer.py

# Monitor GPU usage
watch -n 1 nvidia-smi
```

### Generation

```bash
python model-run.py

# Example prompts:
# "The force of"
# "In electromagnetism"
# "The energy of"
```

## Transfer Learning

The script automatically handles vocabulary size changes:

```
Old checkpoint: 134 characters
New dataset: 170 characters
→ Performs transfer learning:
  - Loads transformer blocks (50 layers)
  - Reinitializes embeddings for new vocab
  - Trains from epoch 0 with extended vocabulary
```

## Performance Notes

- **GPU**: Optimized for NVIDIA GPUs (tested on RTX 3060)
- **Memory**: ~2.8GB VRAM during training
- **CPU Threads**: 6 parallel workers for data loading
- **Batch Size**: 128 (adjust for smaller GPUs)

## Future Improvements

- [ ] Subword tokenization (BPE/WordPiece)
- [ ] Larger model variants (embed_size 512, 8 layers)
- [ ] Fine-tuning on domain-specific physics corpora
- [ ] Quantization for faster inference
- [ ] Multi-GPU distributed training

## License

MIT - This project is for educational purposes.

## References

- Vaswani et al. (2017) - "Attention is All You Need"
- Karpathy (2015) - "The Unreasonable Effectiveness of RNNs"
- Project Gutenberg - Free public domain books
- arXiv - Preprint research papers
# physics-llm
# physics-llm
