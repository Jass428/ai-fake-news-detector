import os
import re
import joblib

MODEL_FILE = "models/fake_news_model.pkl"

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError("Model not found. Run train.py first.")

model = joblib.load(MODEL_FILE)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def predict_news(news_text):
    cleaned = clean_text(news_text)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = max(probabilities) * 100
    result = "FAKE" if prediction == 0 else "REAL"
    return result, confidence

print("=" * 50)
print("        FAKE NEWS DETECTOR")
print("=" * 50)

news = input("\nPaste news text here:\n")
result, confidence = predict_news(news)

print("\nPrediction:", result)
print(f"Model confidence: {confidence:.2f}%")
