# train_text_emojify.py
import os
import json
import joblib
import argparse
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

SAMPLE_DATA = [
    ("I am so happy today!", "😀"),
    ("This is the best day ever", "😀"),
    ("I love you", "❤️"),
    ("I miss you so much", "❤️"),
    ("I'm so sad and depressed", "😢"),
    ("I feel awful", "😢"),
    ("What the heck!?", "😲"),
    ("That's surprising!", "😲"),
    ("I'm furious about this", "😡"),
    ("This makes me so angry", "😡"),
    ("Yay that's awesome", "😀"),
    ("I'm worried", "😢"),
]

def load_dataset(path=None):
    """
    If path provided, expect a JSONL file with {"text": "...", "label": "😀"} lines.
    Otherwise use SAMPLE_DATA.
    """
    if path and os.path.exists(path):
        texts, labels = [], []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line.strip())
                texts.append(obj["text"])
                labels.append(obj["label"])
        return texts, labels
    else:
        texts = [t for t, l in SAMPLE_DATA]
        labels = [l for t, l in SAMPLE_DATA]
        return texts, labels

def build_and_train(X, y, model_out="text_emojify_model.joblib"):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000)),
        ("clf", LogisticRegression(max_iter=200))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    print("Validation accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds))
    joblib.dump(pipe, model_out)
    print(f"Saved model to {model_out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to JSONL dataset (optional).")
    parser.add_argument("--out", type=str, default="text_emojify_model.joblib", help="Output model filename.")
    args = parser.parse_args()
    X, y = load_dataset(args.data)
    build_and_train(X, y, args.out)

if __name__ == "__main__":
    main()
