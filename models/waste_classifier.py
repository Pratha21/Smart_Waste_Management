"""
AI Waste Classifier
--------------------
Uses transfer learning (MobileNetV2, pretrained on ImageNet) to classify
waste images into: organic, recyclable, hazardous.

Two modes:
1. If a trained model file (waste_model.h5) exists, it is loaded and used
   for real predictions.
2. If no trained model exists yet (first run, before you've trained it),
   a lightweight heuristic (average color / texture based) fallback is
   used so the rest of the application (Flask routes, dashboard, DB
   logging) remains fully functional end-to-end without requiring GPU
   training first. Train the real model with train_model.py, and it will
   automatically be picked up on next run.
"""

import os
import numpy as np

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "waste_model.h5")

CLASS_NAMES = ["organic", "recyclable", "hazardous"]

DISPOSAL_TIPS = {
    "organic": "Compostable waste. Dispose in the GREEN bin. Can be converted to compost/biogas.",
    "recyclable": "Recyclable material (plastic/paper/metal/glass). Dispose in the BLUE bin after rinsing.",
    "hazardous": "Hazardous/e-waste. Do NOT mix with regular trash. Take to a designated hazardous-waste collection point.",
}

IMG_SIZE = (224, 224)


class WasteClassifier:
    def __init__(self):
        self.model = None
        self.backend = "heuristic"
        self._try_load_model()

    def _try_load_model(self):
        if not os.path.exists(MODEL_PATH):
            print("[WasteClassifier] No trained model found at models/waste_model.h5.")
            print("[WasteClassifier] Falling back to heuristic classifier.")
            print("[WasteClassifier] Run `python models/train_model.py` after adding a dataset to train the real CNN.")
            return
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.backend = "cnn"
            print("[WasteClassifier] Loaded trained CNN model.")
        except Exception as e:
            print(f"[WasteClassifier] Could not load model ({e}). Using heuristic fallback.")

    # ------------------------------------------------------------------

    def predict(self, image_path):
        if self.backend == "cnn" and self.model is not None:
            return self._predict_cnn(image_path)
        return self._predict_heuristic(image_path)

    def _predict_cnn(self, image_path):
        import tensorflow as tf
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
        arr = tf.keras.preprocessing.image.img_to_array(img)
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)

        preds = self.model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(preds))
        label = CLASS_NAMES[idx]
        confidence = float(preds[idx])
        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
        return label, confidence, probs

    def _predict_heuristic(self, image_path):
        """
        Simple, dependency-light fallback so the full pipeline runs even
        without TensorFlow / a trained model. Uses average pixel
        brightness & color channel dominance as weak signals:
        - Greenish/brown dominant & darker  -> organic
        - Bright, high-blue/metallic tones   -> recyclable
        - Very dark or reddish (batteries/e-waste-like) -> hazardous
        This is ONLY a placeholder — replace by training the real CNN
        (models/train_model.py) for production-grade accuracy.
        """
        from PIL import Image
        img = Image.open(image_path).convert("RGB").resize((100, 100))
        arr = np.asarray(img).astype(float)

        r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
        brightness = (r_mean + g_mean + b_mean) / 3.0

        scores = {"organic": 0.0, "recyclable": 0.0, "hazardous": 0.0}

        # Greenish/brown -> organic
        scores["organic"] += max(0.0, (g_mean - b_mean)) / 255.0
        scores["organic"] += max(0.0, (150 - abs(brightness - 110))) / 150.0

        # Bright & blue/metallic -> recyclable
        scores["recyclable"] += max(0.0, (b_mean - g_mean)) / 255.0
        scores["recyclable"] += max(0.0, (brightness - 140)) / 255.0

        # Very dark or strongly red -> hazardous
        scores["hazardous"] += max(0.0, (r_mean - g_mean)) / 255.0
        scores["hazardous"] += max(0.0, (90 - brightness)) / 90.0 if brightness < 90 else 0.0

        total = sum(scores.values()) + 1e-6
        probs = {k: round(v / total, 4) for k, v in scores.items()}

        # normalize to sum to 1
        s = sum(probs.values()) + 1e-9
        probs = {k: v / s for k, v in probs.items()}

        label = max(probs, key=probs.get)
        confidence = probs[label]
        return label, confidence, probs

    @staticmethod
    def disposal_tip(label):
        return DISPOSAL_TIPS.get(label, "Please dispose responsibly according to local guidelines.")
