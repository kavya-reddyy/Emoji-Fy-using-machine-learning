# infer_text_emojify.py
import joblib
import argparse

def load_model(path="text_emojify_model.joblib"):
    return joblib.load(path)

def predict(model, text):
    return model.predict([text])[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="text_emojify_model.joblib")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    model = load_model(args.model)
    print("Input:", args.text)
    print("Predicted emoji:", predict(model, args.text))

if __name__ == "__main__":
    main()
