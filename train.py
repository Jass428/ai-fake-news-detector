import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FAKE_FILE = "data/Fake.csv"
TRUE_FILE = "data/True.csv"
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "fake_news_model.pkl")

if not os.path.exists(FAKE_FILE):
    raise FileNotFoundError(f"Could not find {FAKE_FILE}")
if not os.path.exists(TRUE_FILE):
    raise FileNotFoundError(f"Could not find {TRUE_FILE}")

print("Loading datasets...")
fake_df = pd.read_csv(FAKE_FILE)
true_df = pd.read_csv(TRUE_FILE)

print("Fake news:", fake_df.shape)
print("Real news:", true_df.shape)

fake_df["label"] = 0
true_df["label"] = 1

df = pd.concat([fake_df, true_df], ignore_index=True)
df = df[["title", "text", "label"]]

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["content"] = df["title"] + " " + df["text"]
df = df[df["content"].str.strip() != ""]
df = df.drop_duplicates(subset=["content"])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

print("\nCleaning text...")
df["content"] = df["content"].apply(clean_text)

X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining examples:", len(X_train))
print("Testing examples:", len(X_test))

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_df=0.95,
        min_df=2,
        ngram_range=(1, 2),
        max_features=200000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nTraining model...")
model.fit(X_train, y_train)
print("Training completed!")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, MODEL_FILE)
print(f"\nModel saved to: {MODEL_FILE}")

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

y_pred = model.predict(X_test)
print("Test articles:", len(X_test))
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
print(confusion_matrix(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Fake", "Real"])
plt.savefig("confusion_matrix.png", dpi=200, bbox_inches="tight")