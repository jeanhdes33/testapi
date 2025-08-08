from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

generator = pipeline("text-generation", model="distilgpt2")

class GenerateRequest(BaseModel):
    prompt: str
    max_length: int = 50

@app.post("/generate")
def generate_text(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt vide")
    result = generator(req.prompt, max_length=req.max_length, do_sample=True, num_return_sequences=1)
    return {"generated_text": result[0]['generated_text']}
