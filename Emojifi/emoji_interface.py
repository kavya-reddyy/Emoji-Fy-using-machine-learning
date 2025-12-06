# infer_image_emojify.py
import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

def load_label_map(data_dir="data"):
    # read class indices from training generator saved JSON if you saved it.
    # For this example assume class order:
    # load from a small JSON 'class_indices.json' if available.
    import json
    path = os.path.join(data_dir, "class_indices.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            inv = {v:k for k,v in json.load(f).items()}
            return [inv[i] for i in range(len(inv))]
    # fallback
    return None

def preprocess(img_path, target_size=(224,224)):
    img = image.load_img(img_path, target_size=target_size)
    arr = image.img_to_array(img)/255.0
    arr = np.expand_dims(arr, 0)
    return arr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--img", required=True)
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    model = load_model(args.model)
    label_list = load_label_map(args.data_dir)
    x = preprocess(args.img)
    preds = model.predict(x)[0]
    idx = np.argmax(preds)
    if label_list:
        label = label_list[idx]
    else:
        label = str(idx)
    print("Predicted label:", label)
    print("Scores:", preds)

if __name__ == "__main__":
    main()
