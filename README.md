# Social Media Stress Detection using NLP

A mini-project that detects stress levels from social media text using interpretable machine learning.

## Features
- Multi-level stress classification (Low / Medium / High)
- Emotion detection (sadness, anger, fear, joy, etc.)
- Cognitive pattern detection (Overgeneralization, Burnout, Catastrophizing, Helplessness)
- Future risk prediction
- FastAPI backend + clean frontend dashboard

## Tech Stack
- BERT (fine-tuned on Dreaddit dataset)
- HuggingFace Transformers
- FastAPI
- HTML / CSS / JS frontend

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download model
Place trained model files in `saved_models/stress_classifier/`

### 3. Run API
```bash
uvicorn api.app:app --reload --port 8000
```

### 4. Open frontend
Open `frontend/index.html` in your browser.

## Project Structure
```
ml-service/
├── api/          # FastAPI backend
├── models/       # Model inference wrappers
├── utils/        # Preprocessing, patterns, thresholds
├── training/     # Training + evaluation scripts
├── frontend/     # Dashboard UI
├── tests/        # Test scripts
└── saved_models/ # Trained model (not tracked in git)
