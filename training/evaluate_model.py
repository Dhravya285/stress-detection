import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "saved_models/stress_classifier"
MAX_LEN    = 128

class StressClassifier:
    def __init__(self):
        print("Loading stress model...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        self.model.eval()

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        probs       = torch.softmax(outputs.logits, dim=1)[0]
        stress_score = probs[1].item()
        label        = "Stress" if stress_score > 0.5 else "No Stress"
        confidence   = round(max(probs).item() * 100, 2)

        return {
            "stress_level":      label,
            "stress_score":      round(stress_score, 4),
            "confidence_percent": confidence
        }

if __name__ == "__main__":
    clf = StressClassifier()
    test_texts = [
        "I am so overwhelmed with exams, I can't sleep anymore",
        "Had a great day at the park with friends!",
        "I always fail no matter how hard I try"
    ]
    for t in test_texts:
        print(f"\nText: {t}")
        print(clf.predict(t))