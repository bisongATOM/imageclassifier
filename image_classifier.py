"""
image_classifier_gui.py

GUI tool for image classification using a pretrained TensorFlow/Keras model.
Built with Tkinter for uploads and OpenCV + NumPy for image preprocessing.
"""

import os
import json
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess


# ------------------ Utility functions ------------------

def load_labels(labels_path):
    """Load class labels from a JSON file."""
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    with open(labels_path, "r") as f:
        return json.load(f)


def preprocess_image(image_path, img_size=224):
    """Read and preprocess image using OpenCV."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError("Cannot read image file.")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size))
    arr = np.asarray(img_resized).astype("float32")
    arr = mobilenet_preprocess(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


# ------------------ GUI Application ------------------

class ImageClassifierApp:
    def __init__(self, root, model_path="saved_model", labels_path="labels.json"):
        self.root = root
        self.root.title("Image Classification Tool 🧠")
        self.root.geometry("600x700")
        self.root.configure(bg="#f0f0f0")

        self.model_path = model_path
        self.labels_path = labels_path
        self.model = None
        self.class_names = None
        self.img_size = 224
        self.image_path = None

        # Load model and labels
        self.load_model()

        # ---------------- UI Components ----------------
        tk.Label(
            root,
            text="🖼️ Image Classifier",
            font=("Arial", 22, "bold"),
            bg="#2e7d32",
            fg="white",
            pady=10
        ).pack(fill="x")

        tk.Button(
            root,
            text="📂 Upload Image",
            font=("Arial", 14),
            command=self.upload_image,
            bg="#4caf50",
            fg="white",
            padx=20,
            pady=10,
            relief="ridge"
        ).pack(pady=20)

        self.preview_label = tk.Label(root, bg="#f0f0f0")
        self.preview_label.pack(pady=10)

        tk.Button(
            root,
            text="🔍 Classify Image",
            font=("Arial", 14),
            command=self.classify_image,
            bg="#2e7d32",
            fg="white",
            padx=20,
            pady=10,
            relief="ridge"
        ).pack(pady=10)

        self.result_text = tk.Label(
            root, text="", font=("Arial", 14), bg="#f0f0f0", fg="#333", justify="left"
        )
        self.result_text.pack(pady=20)


    # ---------------- Load Model ----------------
    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model not found at {self.model_path}")

            self.model = tf.keras.models.load_model(self.model_path)
            self.class_names = load_labels(self.labels_path)

            print("[INFO] Model and labels loaded successfully.")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model or labels:\n{e}")


    # ---------------- Upload Image ----------------
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )

        if file_path:
            try:
                self.image_path = file_path
                img = Image.open(file_path)
                img.thumbnail((400, 400))
                img_tk = ImageTk.PhotoImage(img)
                self.preview_label.configure(image=img_tk)
                self.preview_label.image = img_tk
                self.result_text.config(text="")  # Clear previous results
            except Exception as e:
                messagebox.showerror("Error", f"Failed to display image:\n{e}")


    # ---------------- Classify Image ----------------
    def classify_image(self):
        if not self.image_path:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return

        try:
            arr = preprocess_image(self.image_path, self.img_size)
            preds = self.model.predict(arr)
            preds = preds.flatten()

            # Validate prediction length
            if len(preds) != len(self.class_names):
                raise ValueError("Mismatch between model outputs and label list.")

            top_idx = np.argmax(preds)
            confidence = preds[top_idx] * 100
            label = self.class_names[top_idx]

            # Top 3 predictions
            top_indices = preds.argsort()[::-1][:3]
            result_str = f"✅ Prediction: {label}\n🎯 Confidence: {confidence:.2f}%\n\nTop 3:\n"
            for i in top_indices:
                result_str += f"- {self.class_names[i]}: {preds[i]*100:.2f}%\n"

            self.result_text.config(text=result_str)

        except Exception as e:
            messagebox.showerror("Error", f"Classification failed:\n{e}")


# ---------------- Run GUI ----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClassifierApp(root)
    root.mainloop()
