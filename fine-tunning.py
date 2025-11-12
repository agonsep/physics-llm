import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import json

# === Configuration ===
CONFIG = {
    'model_name': 'deepseek-ai/deepseek-coder-6.7b-base',  # Base model
    # Or use: 'deepseek-ai/deepseek-coder-6.7b-instruct' for instruct version
    'output_dir': './deepseek_finetuned',
    'lora_output_dir': './deepseek_lora_adapter',
    'max_length': 2048,  # DeepSeek supports long context
    'batch_size': 1,  # Small batch for 6.7B model
    'gradient_accumulation_steps': 8,  # Simulate larger batch
    'learning_rate': 2e-4,
    'num_epochs': 3,
    'save_steps': 50,
    'logging_steps': 10,
    'use_4bit': True,  # Use 4-bit quantization to save memory
}

print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
if not torch.cuda.is_available():
    print("⚠️  WARNING: No GPU detected. Fine-tuning 6.7B model on CPU will be extremely slow!")
    print("Consider using a smaller model like 'gpt2' or get GPU access.")

# === Step 1: Prepare Training Data ===
# Sample coding data - customize this for your use case!
training_data = [
    {
        "instruction": "Write a Python function to calculate fibonacci numbers",
        "input": "",
        "output": """def fibonacci(n):
    \"\"\"Calculate the nth fibonacci number using iteration.
    
    Args:
        n: The position in fibonacci sequence (0-indexed)
        
    Returns:
        The fibonacci number at position n
    \"\"\"
    if n <= 1:
        return n
    
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    
    return b

# Example usage
print(fibonacci(10))  # Output: 55"""
    },
    {
        "instruction": "Create a REST API endpoint for user authentication",
        "input": "using Flask",
        "output": """from flask import Flask, request, jsonify
from werkzeug.security import check_password_hash
import jwt
import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'

@app.route('/api/auth/login', methods=['POST'])
def login():
    \"\"\"Authenticate user and return JWT token.\"\"\"
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')
        
        # Validate input
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
        
        # Query user from database (example)
        user = User.query.filter_by(email=email).first()
        
        if not user or not check_password_hash(user.password_hash, password):
            return jsonify({'error': 'Invalid credentials'}), 401
        
        # Generate JWT token
        token = jwt.encode({
            'user_id': user.id,
            'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
        }, app.config['SECRET_KEY'])
        
        return jsonify({
            'token': token,
            'user': {
                'id': user.id,
                'email': user.email,
                'name': user.name
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)"""
    },
    {
        "instruction": "Write a binary search algorithm",
        "input": "with type hints and documentation",
        "output": """def binary_search(arr: list[int], target: int) -> int:
    \"\"\"
    Perform binary search on a sorted array.
    
    Args:
        arr: A sorted list of integers
        target: The value to search for
        
    Returns:
        The index of target if found, -1 otherwise
        
    Time Complexity: O(log n)
    Space Complexity: O(1)
    
    Example:
        >>> binary_search([1, 3, 5, 7, 9], 5)
        2
        >>> binary_search([1, 3, 5, 7, 9], 4)
        -1
    \"\"\"
    left, right = 0, len(arr) - 1
    
    while left <= right:
        mid = left + (right - left) // 2
        
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return -1"""
    },
    {
        "instruction": "Create a simple neural network class",
        "input": "using PyTorch",
        "output": """import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNN(nn.Module):
    \"\"\"A simple feedforward neural network.
    
    Architecture:
        - Input layer: variable size
        - Hidden layer: 128 neurons with ReLU
        - Hidden layer: 64 neurons with ReLU
        - Output layer: variable size
    \"\"\"
    
    def __init__(self, input_size: int, output_size: int):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        \"\"\"Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        \"\"\"
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Example usage
model = SimpleNN(input_size=784, output_size=10)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\")"""
    },
    # Add more examples here - aim for 100-1000 for good results
]

def format_prompt(instruction, input_text, output_text):
    """Format data for DeepSeek-Coder"""
    if input_text:
        # DeepSeek format with input
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output_text}"""
    else:
        # DeepSeek format without input
        prompt = f"""### Instruction:
{instruction}

### Response:
{output_text}"""
    return prompt

# Format training data
formatted_data = [
    {"text": format_prompt(item["instruction"], item["input"], item["output"])}
    for item in training_data
]

# Save training data
with open("coding_training_data.json", "w") as f:
    json.dump(training_data, f, indent=2)

print(f"Training samples: {len(formatted_data)}")

# === Step 2: Load Model with Quantization ===
print(f"\nLoading DeepSeek-Coder model (this may take a few minutes)...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    CONFIG['model_name'],
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token

# Load model with 4-bit quantization to save memory
if CONFIG['use_4bit'] and torch.cuda.is_available():
    from transformers import BitsAndBytesConfig
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['model_name'],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
else:
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['model_name'],
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True
    )

print(f"✅ Model loaded successfully")

# === Step 3: Configure LoRA ===
lora_config = LoraConfig(
    r=16,  # Rank of the update matrices
    lora_alpha=32,  # Scaling factor
    target_modules=[
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# === Step 4: Prepare Dataset ===
def tokenize_function(examples):
    """Tokenize the text data"""
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding=False,  # We'll pad dynamically
    )
    result["labels"] = result["input_ids"].copy()
    return result

dataset = Dataset.from_list(formatted_data)
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset.column_names
)

print(f"Tokenized dataset ready: {len(tokenized_dataset)} samples")

# === Step 5: Training Arguments ===
training_args = TrainingArguments(
    output_dir=CONFIG['output_dir'],
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    learning_rate=CONFIG['learning_rate'],
    fp16=torch.cuda.is_available(),
    logging_steps=CONFIG['logging_steps'],
    save_steps=CONFIG['save_steps'],
    save_total_limit=2,
    report_to="none",
    optim="paged_adamw_8bit" if CONFIG['use_4bit'] else "adamw_torch",
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# === Step 6: Train ===
print("\n" + "="*60)
print("🚀 Starting fine-tuning with LoRA...")
print("="*60 + "\n")

trainer.train()

# === Step 7: Save the Model ===
print("\n💾 Saving fine-tuned model...")
model.save_pretrained(CONFIG['lora_output_dir'])
tokenizer.save_pretrained(CONFIG['lora_output_dir'])

print(f"✅ LoRA adapter saved to: {CONFIG['lora_output_dir']}")

# === Step 8: Test the Model ===
def generate_code(prompt, max_length=512):
    """Generate code using the fine-tuned model"""
    model.eval()
    
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to('cuda') for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Test the fine-tuned model
print("\n" + "="*60)
print("🧪 Testing fine-tuned model")
print("="*60)

test_prompts = [
    "### Instruction:\nWrite a Python function to reverse a string\n\n### Response:\n",
    "### Instruction:\nCreate a simple web scraper\n\n### Input:\nusing BeautifulSoup\n\n### Response:\n",
]

for prompt in test_prompts:
    print(f"\n📝 Prompt:\n{prompt}")
    print(f"\n🤖 Generated Code:")
    print("-" * 60)
    print(generate_code(prompt, max_length=400))
    print("=" * 60)

print("\n✅ Fine-tuning complete!")
print(f"\n📁 Files saved:")
print(f"   - LoRA adapter: {CONFIG['lora_output_dir']}")
print(f"   - Training data: coding_training_data.json")