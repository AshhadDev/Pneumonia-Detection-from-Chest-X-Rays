"""
Flask REST API for Pneumonia Detection
Endpoints:
  POST /api/predict  — Upload X-ray image, get prediction
  GET  /api/health   — Health check
  GET  /api/info     — Model info
"""

import os
import sys
import json
import base64
import io
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))
from inference import get_detector

app = Flask(__name__,
            static_folder='../frontend/static',
            template_folder='../frontend')
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '../frontend/static/uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'dcm'}

detector = get_detector()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': detector.model is not None,
        'mode': 'inference' if detector.model is not None else 'simulation'
    })


@app.route('/api/info', methods=['GET'])
def info():
    return jsonify({
        'model': 'MobileNetV2 + Custom Head (Transfer Learning)',
        'framework': 'TensorFlow / Keras',
        'preprocessing': 'OpenCV CLAHE + Gaussian Blur',
        'input_size': '224×224 RGB',
        'classes': ['NORMAL', 'PNEUMONIA'],
        'dataset': 'Kaggle Chest X-Ray Images (Pneumonia)',
        'dataset_size': '5,863 X-Ray images',
        'train_split': '80%',
        'val_split': '10%',
        'test_split': '10%',
        'augmentation': [
            'Rotation ±15°', 'Width/Height shift ±10%',
            'Zoom ±10%', 'Horizontal flip', 'CLAHE equalization'
        ],
        'architecture': {
            'base': 'MobileNetV2 (ImageNet pretrained)',
            'head': 'GAP → Dense(256) → BN → Dropout(0.5) → Dense(128) → BN → Dropout(0.3) → Sigmoid',
            'training': 'Two-phase: freeze base → fine-tune top 30 layers'
        }
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'File type not allowed. Use: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

    try:
        image_bytes = file.read()

        # Get prediction
        result = detector.predict(image_bytes)

        # Encode image for response (thumbnail)
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            img.thumbnail((400, 400))
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=85)
            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            result['image_preview'] = f'data:image/jpeg;base64,{img_b64}'
        except Exception:
            result['image_preview'] = None

        return jsonify({
            'success': True,
            'filename': file.filename,
            **result
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("Starting Pneumonia Detection API...")
    print(f"Model mode: {'Loaded' if detector.model else 'Simulation'}")
    app.run(host='0.0.0.0', port=5000, debug=True)