
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
import os
import tkinter as tk
from tkinter import filedialog
import sys

# Where to save/load the trained model
BIN_MODEL = 'bin_classifier.keras'
IMG_SIZE = 160  # Image size for model input


def load_model_if_exists(path=BIN_MODEL):
    """Load the trained model if it exists."""
    if os.path.exists(path):
        print(f"Loading model from {path}")
        return tf.keras.models.load_model(path)
    return None

def predict_bin_fill_level(model, img_path, show=True):
    """Load image, preprocess, predict fill level, and show result."""
    # Open and preprocess the image
    img = Image.open(img_path).convert('RGB')
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img_resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    # Make prediction
    pred = model.predict(arr)[0]
    level_idx = int(np.argmax(pred))
    confidence = float(pred[level_idx])
    labels = ['Empty Bin', 'Half Full Bin', 'Completely Full Bin']

    result_text = f"{labels[level_idx]} ({confidence*100:.1f}%)"
    print(f"Prediction for '{img_path}': {result_text}")

    # Show the image with prediction
    if show:
        plt.figure(figsize=(8, 6))
        plt.imshow(Image.open(img_path))
        plt.axis('off')
        plt.title(result_text)
        plt.show()

def choose_file():
    """Open a file dialog to choose an image file. Returns the selected path."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askopenfilename(
        title='Select an image', 
        filetypes=[('Image files', '*.png;*.jpg;*.jpeg;*.bmp;*.gif'), ('All files', '*.*')]
    )
    return path if path else None

def main():
    # Load the trained model
    model = load_model_if_exists(BIN_MODEL)
    if model is None:
        print(f"Error: No trained model found at '{BIN_MODEL}'")
        return

    while True:
        print("\n📸 Please select an image to analyze (or cancel to exit)...")
        img_path = choose_file()
        
        if not img_path:
            print("No file selected. Exiting...")
            break
            
        predict_bin_fill_level(model, img_path, show=True)
        
        choice = input("\nAnalyze another image? (y/n): ").lower()
        if choice != 'y':
            break

if __name__ == '__main__':
    main()        