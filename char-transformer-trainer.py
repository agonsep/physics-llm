import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import re
from pathlib import Path
import math
import matplotlib.pyplot as plt
from datetime import datetime

file_name = "technical_corpus.txt"
# === Configuration ===
CONFIG = {
    'block_size': 128,
    'embed_size': 256,
    'num_heads': 8,
    'num_layers': 4,
    'ff_hidden': 512,
    'batch_size': 128,        # ← Increased from 32 (4x more data per step)
    'learning_rate': 1e-3,
    'epochs': 150,
    'train_split': 0.9,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'dropout': 0.1,
    'grad_clip': 1.0,
    'warmup_steps': 1000,
    'early_stopping_patience': 20,
    'num_workers': 6,         # ← Added for parallel data loading on CPU
}

print(f"Using device: {CONFIG['device']}")

# === Step 1: Load and Clean Text ===
file_path = Path(file_name)
if not file_path.exists():
    raise FileNotFoundError(f"File '{file_path}' not found")

with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Keep case for better expressiveness
text = re.sub(r'\s+', ' ', raw_text)

# === Step 2: Tokenize (Character-Level) ===
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
tokens = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

print(f"Vocabulary size: {vocab_size}")
print(f"Total tokens: {len(tokens)}")

# === Step 3: Dataset and DataLoader ===
class CharDataset(Dataset):
    def __init__(self, tokens, block_size):
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx):
        x = self.tokens[idx:idx + self.block_size]
        y = self.tokens[idx + 1:idx + self.block_size + 1]
        return x, y

# Train/Val Split
split_idx = int(len(tokens) * CONFIG['train_split'])
train_tokens = tokens[:split_idx]
val_tokens = tokens[split_idx:]

train_dataset = CharDataset(train_tokens, CONFIG['block_size'])
val_dataset = CharDataset(val_tokens, CONFIG['block_size'])

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG['batch_size'],
    shuffle=True,
    num_workers=CONFIG['num_workers'],
    pin_memory=True if CONFIG['device'] == 'cuda' else False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG['batch_size'],
    shuffle=False,
    num_workers=CONFIG['num_workers'],
    pin_memory=True if CONFIG['device'] == 'cuda' else False
)

print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

# === Step 4: Build Transformer Model ===
class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, ff_hidden, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_size, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_size, ff_hidden),
            nn.GELU(),
            nn.Linear(ff_hidden, embed_size),
        )
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        # Self-attention with residual
        attn_out, _ = self.attention(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))

        return x

class CharTransformer(nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, num_layers, ff_hidden, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(512, embed_size)  # Support up to 512 positions

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_size, num_heads, ff_hidden, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_size)
        self.head = nn.Linear(embed_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        seq_len = x.shape[1]
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)

        # Embedding + positional encoding
        x = self.embed(x) + self.pos_embed(pos)
        x = self.dropout(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)

        x = self.norm(x)
        logits = self.head(x)

        return logits

model = CharTransformer(
    vocab_size,
    CONFIG['embed_size'],
    CONFIG['num_heads'],
    CONFIG['num_layers'],
    CONFIG['ff_hidden'],
    CONFIG['dropout']
)
model = model.to(CONFIG['device'])

print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

# === Step 5: Learning Rate Warmup Scheduler ===
class WarmupScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, initial_lr):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.initial_lr = initial_lr
        self.step_num = 0

    def step(self):
        self.step_num += 1

        if self.step_num < self.warmup_steps:
            # Linear warmup
            lr = self.initial_lr * (self.step_num / self.warmup_steps)
        else:
            # Cosine annealing decay
            progress = (self.step_num - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.initial_lr * 0.5 * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

# === Step 6: Training Setup ===
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-5)

total_steps = len(train_loader) * CONFIG['epochs']
scheduler = WarmupScheduler(optimizer, CONFIG['warmup_steps'], total_steps, CONFIG['learning_rate'])

# === Step 6b: Checkpoint Resumption ===
save_dir = Path(__file__).parent
# Derive checkpoint name from input file
checkpoint_name = Path(file_name).stem + "_model.pt"
save_path = save_dir / checkpoint_name

start_epoch = 0
best_val_loss = float('inf')
train_losses = []
val_losses = []

if save_path.exists():
    print(f"\nLoading checkpoint from: {save_path}")
    checkpoint = torch.load(save_path, map_location=CONFIG['device'], weights_only=False)

    old_vocab_size = checkpoint['model_state_dict']['embed.weight'].shape[0]
    old_embed_size = checkpoint['model_state_dict']['embed.weight'].shape[1]

    # Check if vocabulary size changed (transfer learning scenario)
    if old_vocab_size != vocab_size:
        print(f"\n⚠ Vocabulary size mismatch detected:")
        print(f"  Old checkpoint: {old_vocab_size} characters")
        print(f"  New dataset: {vocab_size} characters")
        print(f"  Performing transfer learning...\n")

        # Load only the transformer blocks (they're architecture-independent)
        try:
            checkpoint_state = checkpoint['model_state_dict']

            # Manually load only transformer blocks and layer norm
            # Skip: embed.weight, head.weight, head.bias (these depend on vocab size)
            transfer_keys = {}
            for key, value in checkpoint_state.items():
                if 'blocks.' in key or 'norm' in key:  # Transformer blocks and final layer norm
                    transfer_keys[key] = value

            model_state = model.state_dict()
            model_state.update(transfer_keys)
            model.load_state_dict(model_state)

            print(f"✓ Loaded transformer blocks from checkpoint")
            print(f"  Transferred {len(transfer_keys)} layers from old model")

            # The embedding and head layers will be initialized randomly for new characters
            # This is transfer learning: reuse transformer knowledge, adapt vocabulary
            start_epoch = 0  # Start fresh with new vocabulary
            best_val_loss = float('inf')
            train_losses = []
            val_losses = []

            print(f"✓ Starting training from epoch 0 with extended vocabulary")
            print(f"  Transformer blocks preserve learned patterns")
            print(f"  Embedding/output layers adapt to new {vocab_size} characters\n")

        except Exception as e:
            print(f"✗ Transfer learning failed: {e}")
            print(f"  Starting from scratch instead...\n")
    else:
        # Normal checkpoint loading (same vocabulary)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Resume from this epoch
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', checkpoint['val_loss'])
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])

        print(f"Resuming from epoch {start_epoch}")
        print(f"Best validation loss so far: {best_val_loss:.4f}")
else:
    print(f"\nNo checkpoint found. Starting from epoch 0")

def train_epoch(model, loader, loss_fn, optimizer, scheduler, device, grad_clip=1.0):
    model.train()
    total_loss = 0

    for X_batch, Y_batch in loader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        # Forward pass
        y_pred = model(X_batch)
        loss = loss_fn(y_pred.view(-1, vocab_size), Y_batch.view(-1))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for X_batch, Y_batch in loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            y_pred = model(X_batch)
            loss = loss_fn(y_pred.view(-1, vocab_size), Y_batch.view(-1))
            total_loss += loss.item()

    return total_loss / len(loader)

def perplexity(loss):
    return math.exp(loss)

# === Step 7: Training Loop with Early Stopping ===
patience_counter = 0

print(f"\nStarting training from epoch {start_epoch}...\n")
start_time = datetime.now()

for epoch in range(start_epoch, CONFIG['epochs']):
    train_loss = train_epoch(
        model, train_loader, loss_fn, optimizer, scheduler,
        CONFIG['device'], CONFIG['grad_clip']
    )
    val_loss = validate(model, val_loader, loss_fn, CONFIG['device'])

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if epoch % 5 == 0:
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} (PPL: {perplexity(train_loss):.2f}) | "
              f"Val Loss: {val_loss:.4f} (PPL: {perplexity(val_loss):.2f})")

    # Early stopping with best model saving
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.__dict__,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'config': CONFIG,
            'stoi': stoi,
            'itos': itos,
            'vocab_size': vocab_size,
        }, save_path)
    else:
        patience_counter += 1
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch}")
            break

elapsed = datetime.now() - start_time
print(f"\nTraining completed in {elapsed}")
print(f"Best model saved to: {save_path}")
print(f"Best validation loss: {best_val_loss:.4f} (PPL: {perplexity(best_val_loss):.2f})")

# === Step 8: Plot Training History ===
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss', alpha=0.8)
plt.plot(val_losses, label='Val Loss', alpha=0.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training History')
plt.grid(True, alpha=0.3)
plt.savefig(save_dir / 'training_history.png', dpi=100, bbox_inches='tight')
print(f"Training plot saved to: {save_dir / 'training_history.png'}")

# === Step 9: Load Best Model for Generation ===
checkpoint = torch.load(save_path, map_location=CONFIG['device'], weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

# === Step 10: Text Generation with Sampling ===
def generate(model, start_text, length, stoi, itos, block_size, device, temperature=1.0, top_k=None):
    """
    Generate text from model.

    Args:
        model: Trained model
        start_text: Starting text
        length: Number of characters to generate
        stoi: Character to index mapping
        itos: Index to character mapping
        block_size: Context window size
        device: Device to run on
        temperature: Controls randomness (lower = more deterministic)
        top_k: If set, only sample from top-k most likely tokens
    """
    model.eval()

    # Filter start_text to only known characters
    start_text = ''.join([ch for ch in start_text if ch in stoi])
    if not start_text:
        start_text = itos[0]  # Use first character in vocab

    # Initialize with start text
    input_ids = [stoi[ch] for ch in start_text]

    # Pad if necessary
    if len(input_ids) < block_size:
        input_ids = [stoi[itos[0]]] * (block_size - len(input_ids)) + input_ids
    else:
        input_ids = input_ids[-block_size:]

    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    output = start_text

    with torch.no_grad():
        for _ in range(length):
            y_pred = model(input_tensor)

            # Apply temperature
            logits = y_pred[0, -1] / temperature

            # Top-k filtering
            if top_k is not None:
                top_k_logits, top_k_indices = torch.topk(logits, top_k)
                logits_filtered = torch.full_like(logits, float('-inf'))
                logits_filtered[top_k_indices] = top_k_logits
                logits = logits_filtered

            probs = torch.softmax(logits, dim=0)

            # Sample from distribution
            next_token = torch.multinomial(probs, 1).item()
            next_char = itos[next_token]
            output += next_char

            # Sliding window
            input_tensor = torch.cat([
                input_tensor[:, 1:],
                torch.tensor([[next_token]], dtype=torch.long).to(device)
            ], dim=1)

    return output

# === Step 11: Generate Sample Text ===
print("\n" + "="*50)
print("Generated Text (temperature=0.8):")
print("="*50 + "\n")
print(generate(
    model,
    start_text="once upon a ",
    length=500,
    stoi=stoi,
    itos=itos,
    block_size=CONFIG['block_size'],
    device=CONFIG['device'],
    temperature=0.8,
    top_k=50  # Use top-50 tokens
))

print("\n" + "="*50)
print("Generated Text (temperature=1.2, more creative):")
print("="*50 + "\n")
print(generate(
    model,
    start_text="the quick ",
    length=500,
    stoi=stoi,
    itos=itos,
    block_size=CONFIG['block_size'],
    device=CONFIG['device'],
    temperature=1.2,
    top_k=50
))
