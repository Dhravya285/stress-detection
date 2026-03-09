from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained('saved_models/stress_classifier')
model = AutoModelForSequenceClassification.from_pretrained('saved_models/stress_classifier')
model.eval()
print('✅ Stress model loaded successfully!')

# Quick prediction test
inputs = tokenizer('I am overwhelmed and exhausted', return_tensors='pt', truncation=True, padding=True)
with torch.no_grad():
    outputs = model(**inputs)
probs = torch.softmax(outputs.logits, dim=1)[0]
print(f'Stress score: {round(probs[1].item(), 4)}')