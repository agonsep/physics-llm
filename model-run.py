import torch
import torch.nn as nn

# === Model Definition (must match training) ===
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

# === Text Generation Function ===
def generate(model, start_text, length, stoi, itos, block_size, device, temperature=0.8):
    """Generate text from a starting prompt"""
    model.eval()
    
    # Filter start_text to only known characters
    start_text = ''.join([ch for ch in start_text if ch in stoi])
    if not start_text:
        start_text = ' '
    
    # Initialize with start text
    input_ids = [stoi[ch] for ch in start_text]
    
    # Pad if necessary
    if len(input_ids) < block_size:
        input_ids = [stoi[' ']] * (block_size - len(input_ids)) + input_ids
    else:
        input_ids = input_ids[-block_size:]  # Take last block_size chars
    
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    output = start_text
    
    with torch.no_grad():
        for _ in range(length):
            y_pred = model(input_tensor)
            
            # Apply temperature
            logits = y_pred[0, -1] / temperature
            probs = torch.softmax(logits, dim=0)
            
            # Sample from distribution
            next_token = torch.multinomial(probs, 1).item()
            next_char = itos[next_token]
            output += next_char
            
            # Sliding window: remove first token, add new token
            input_tensor = torch.cat([
                input_tensor[:, 1:], 
                torch.tensor([[next_token]], dtype=torch.long).to(device)
            ], dim=1)
    
    return output

# === Load Model ===
def load_model(model_path):
    """Load the trained model and its configuration"""
    print(f"Loading model from: {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    # Extract saved data
    config = checkpoint['config']
    stoi = checkpoint['stoi']
    itos = checkpoint['itos']
    vocab_size = len(stoi)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = CharTransformer(
        vocab_size=vocab_size,
        embed_size=config['embed_size'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        ff_hidden=config['ff_hidden']
    )
    
    # Load trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Training validation loss: {checkpoint['val_loss']:.4f}")
    print(f"Trained for {checkpoint['epoch']} epochs\n")
    
    return model, stoi, itos, config['block_size'], device

# === Main Interactive Loop ===
def main():
    # Path to your saved model
    model_path = "./technical_corpus_model.pt"
    
    # Load the model
    try:
        model, stoi, itos, block_size, device = load_model(model_path)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        print("Please train the model first using the training script.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    print("=" * 60)
    print("Text Generation Interface")
    print("=" * 60)
    print("Commands:")
    print("  - Enter a prompt to generate text")
    print("  - Type 'quit' or 'exit' to stop")
    print("  - Type 'help' for options")
    print("=" * 60)
    
    # Default settings
    length = 20
    temperature = 0.8
    
    while True:
        print()
        prompt = input("Enter your prompt: ").strip()
        
        # Handle commands
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if prompt.lower() == 'help':
            print("\nOptions:")
            print(f"  Current length: {length} characters")
            print(f"  Current temperature: {temperature}")
            print("\nTo change settings, type:")
            print("  'length <number>' - e.g., 'length 500'")
            print("  'temp <number>' - e.g., 'temp 1.2'")
            print("\nTemperature guide:")
            print("  0.5 = Conservative, predictable")
            print("  0.8 = Balanced (default)")
            print("  1.2 = Creative, more random")
            continue
        
        # Handle settings
        if prompt.lower().startswith('length '):
            try:
                length = int(prompt.split()[1])
                print(f"Length set to {length}")
                continue
            except:
                print("Invalid length. Use: length <number>")
                continue
        
        if prompt.lower().startswith('temp '):
            try:
                temperature = float(prompt.split()[1])
                print(f"Temperature set to {temperature}")
                continue
            except:
                print("Invalid temperature. Use: temp <number>")
                continue
        
        # Generate text
        if prompt:
            print(f"\nGenerating {length} characters with temperature {temperature}...")
            print("-" * 60)
            
            generated_text = generate(
                model=model,
                start_text=prompt,
                length=length,
                stoi=stoi,
                itos=itos,
                block_size=block_size,
                device=device,
                temperature=temperature
            )
            
            print(generated_text)
            print("-" * 60)
        else:
            print("Please enter a prompt or type 'help' for options.")

if __name__ == "__main__":
    main()