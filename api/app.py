import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

from utils.preprocessing import clean_text
from utils.cognitive_patterns import detect_cognitive_pattern
from utils.thresholds import get_stress_level, get_future_risk

# ── Config ───────────────────────────────────────────────
STRESS_MODEL_PATH = "saved_models/stress_classifier"
MAX_LEN           = 128

# ── Load Models ──────────────────────────────────────────
print("Loading stress model...")
tokenizer    = AutoTokenizer.from_pretrained(STRESS_MODEL_PATH)
stress_model = AutoModelForSequenceClassification.from_pretrained(STRESS_MODEL_PATH)
stress_model.eval()

print("Loading emotion model...")
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    framework="pt",
    top_k=1
)
print("✅ All models loaded!")

# ── App ──────────────────────────────────────────────────
app = FastAPI(title="Stress Detection API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Schemas ──────────────────────────────────────────────
class TextInput(BaseModel):
    text: str

class PredictionOutput(BaseModel):
    input_text:         str
    stress_level:       str
    stress_score:       float
    confidence_percent: float
    emotion:            str
    emotion_score:      float
    cognitive_patterns: list
    future_risk:        str

# ── Routes ───────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "Stress Detection API is running ✅"}

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}

@app.post("/predict", response_model=PredictionOutput)
def predict(input: TextInput):
    text = clean_text(input.text)

    # Stress prediction
    inputs = tokenizer(
        text, return_tensors="pt",
        truncation=True, padding=True, max_length=MAX_LEN
    )
    with torch.no_grad():
        outputs = stress_model(**inputs)

    probs        = torch.softmax(outputs.logits, dim=1)[0]
    stress_score = round(probs[1].item(), 4)
    confidence   = round(max(probs).item() * 100, 2)

    # Emotion
    emotion_result = emotion_model(text)
    emotion        = emotion_result[0][0]["label"]
    emotion_score  = round(emotion_result[0][0]["score"], 4)

    return PredictionOutput(
        input_text         = input.text,
        stress_level       = get_stress_level(stress_score),
        stress_score       = stress_score,
        confidence_percent = confidence,
        emotion            = emotion,
        emotion_score      = emotion_score,
        cognitive_patterns = detect_cognitive_pattern(text),
        future_risk        = get_future_risk(stress_score)
    )