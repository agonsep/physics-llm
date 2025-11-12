# load_finetuned_deepseek.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def load_finetuned_model():
    """Load the fine-tuned DeepSeek model"""
    base_model_name = "deepseek-ai/deepseek-coder-6.7b-base"
    lora_adapter_path = "./deepseek_lora_adapter"
    
    print("Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, lora_adapter_path)
    model.eval()
    
    return model, tokenizer

def generate_code(model, tokenizer, instruction, input_text="", max_length=512):
    """Generate code from instruction"""
    if input_text:
        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""
    else:
        prompt = f"""### Instruction:
{instruction}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Example usage
if __name__ == "__main__":
    model, tokenizer = load_finetuned_model()
    
    result = generate_code(
        model, 
        tokenizer,
        instruction="Write a function to merge 5 sorted lists",
        input_text="in Python"
    )
    
    print(result)