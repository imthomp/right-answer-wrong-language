from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import uvicorn

# --- CONFIGURATION ---
BASE_MODEL_ID = "meta-llama/Llama-3.1-8B"  # Or whichever model performed best
ADAPTER_PATH = "./models/Llama-3.1-8B_finetuned" # Path to your saved adapter

# --- APP SETUP ---
app = FastAPI(title="Needle-Haystack QA API")

class QueryRequest(BaseModel):
    context: str
    question: str

print("Loading Model... (This may take a minute)")

# 1. Load Base Model (Quantized)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True 
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, local_files_only=True)

# 2. Load Fine-Tuned Adapter
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("Model Loaded!")

@app.post("/generate")
def generate_answer(request: QueryRequest):
    try:
        # Format prompt exactly as we trained it
        prompt = f"Context: {request.context}\n\nQuestion: {request.question}\nAnswer:"
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192).to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=50, 
                do_sample=False, 
                pad_token_id=tokenizer.eos_token_id
            )
            
        # Decode only the new tokens
        new_tokens = outputs[0, inputs["input_ids"].shape[1]:]
        response_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        return {"answer": response_text}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run locally on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)