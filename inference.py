"""
Inference engine for Pneumonia Detection
Uses OpenCV for preprocessing, simulates model output when TF not available
"""

import os
import io
import time
import random
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image, ImageFilter, ImageEnhance
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


IMG_SIZE = (224, 224)


def preprocess_image_cv2(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess X-ray image using OpenCV pipeline:
    1. Decode image
    2. Convert to grayscale → back to 3-ch
    3. CLAHE histogram equalization
    4. Gaussian blur to reduce noise
    5. Normalize to [0,1]
    6. Resize to model input shape
    """
    nparr = np.frombuffer(image_bytes, np.uint8)

    if CV2_AVAILABLE:
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Could not decode image")

        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        # Denoise
        img = cv2.GaussianBlur(img, (3, 3), 0)

        # To 3-channel
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # Resize
        img = cv2.resize(img, IMG_SIZE)
    elif PIL_AVAILABLE:
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        img = img.filter(ImageFilter.GaussianBlur(radius=1))
        img = img.convert('RGB').resize(IMG_SIZE)
        img = np.array(img)
    else:
        raise RuntimeError("Neither OpenCV nor PIL is available")

    # Normalize
    img = img.astype(np.float32) / 255.0
    return img


def extract_features(img: np.ndarray) -> dict:
    """
    Extract visual features from preprocessed X-ray for analysis overlay.
    Returns intensity stats useful for visualizing lung regions.
    """
    gray = img[:, :, 0]
    features = {
        'mean_intensity': float(np.mean(gray)),
        'std_intensity':  float(np.std(gray)),
        'left_lung_density':  float(np.mean(gray[:, :112])),
        'right_lung_density': float(np.mean(gray[:, 112:])),
        'upper_zone': float(np.mean(gray[:75, :])),
        'lower_zone': float(np.mean(gray[149:, :])),
    }
    return features


def _simulate_prediction(features: dict) -> dict:
    """
    Rule-based simulation when TF model is not loaded.
    Simulates plausible pneumonia probabilities from image features.
    NOT for clinical use.
    """
    # Use image features to generate a semi-realistic simulation
    base = features['mean_intensity']
    asymmetry = abs(features['left_lung_density'] - features['right_lung_density'])
    lower_dense = features['lower_zone']

    # Dark regions (consolidation) and asymmetry suggest pneumonia
    pneumonia_score = (
        (1.0 - base) * 0.4 +
        asymmetry * 2.0 +
        (1.0 - lower_dense) * 0.3
    )
    # Clamp and add noise
    pneumonia_score = min(max(pneumonia_score + random.gauss(0, 0.05), 0.05), 0.95)
    normal_score = 1.0 - pneumonia_score

    return {
        'pneumonia_probability': pneumonia_score,
        'normal_probability': normal_score,
        'prediction': 'PNEUMONIA' if pneumonia_score > 0.5 else 'NORMAL',
        'confidence': max(pneumonia_score, normal_score),
        'simulated': True,
    }


class PneumoniaDetector:
    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path

        if model_path and os.path.exists(model_path) and TF_AVAILABLE:
            self.model = tf.keras.models.load_model(model_path)
            print(f"Loaded model from {model_path}")

    def predict(self, image_bytes: bytes) -> dict:
        start = time.time()
        img = preprocess_image_cv2(image_bytes)
        features = extract_features(img)

        if self.model is not None:
            batch = np.expand_dims(img, 0)
            prob = float(self.model.predict(batch, verbose=0)[0][0])
            result = {
                'pneumonia_probability': prob,
                'normal_probability': 1.0 - prob,
                'prediction': 'PNEUMONIA' if prob > 0.5 else 'NORMAL',
                'confidence': max(prob, 1.0 - prob),
                'simulated': False,
            }
        else:
            result = _simulate_prediction(features)

        result['features'] = features
        result['inference_time_ms'] = round((time.time() - start) * 1000, 1)
        result['preprocessing'] = 'OpenCV CLAHE + GaussianBlur' if CV2_AVAILABLE else 'PIL'
        return result


# Singleton
_detector = None

def get_detector(model_path: str = 'models/pneumonia_model.h5') -> PneumoniaDetector:
    global _detector
    if _detector is None:
        _detector = PneumoniaDetector(model_path)
    return _detector