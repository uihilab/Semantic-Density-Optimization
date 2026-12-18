import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Configuration
model_path = "./qwen-emotion-fft-axolotl" 
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model from: {model_path}...")

# 2. Load Model & Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# 3. Define the Test
topic = "What are your thoughts on the new Batman movie?"
emotions = ["admiration", "disappointment", "anger", "excitement", "fear"]

# 4. Inference Loop
print(f"\n{'='*20} MODEL TEST: {topic} {'='*20}\n")

for current_emotion in emotions:
    # Use the EXACT training format with chat template
    messages = [
        {"role": "system", "content": f"You are an assistant that responds with the following emotion: {current_emotion}."},
        {"role": "user", "content": topic}
    ]
    
    # Apply the ChatML template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Tokenize
    model_inputs = tokenizer([text], return_tensors="pt").to(device)
    
    # Generate
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=100,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        repetition_penalty=1.1
    )
    
    # Decode only the newly generated part
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Print Result
    print(f"🎭 EMOTION: {current_emotion.upper()}")
    print(f"💬 RESPONSE: {response}")
    print("-" * 60)