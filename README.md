# 🫁 Pneumonia Detection Using Deep Learning

A deep learning-based web application for detecting **Pneumonia** from Chest X-ray images using **Transfer Learning (MobileNetV2)**. The project provides a user-friendly web interface and a Flask REST API for image upload and prediction.

> **⚠️ Disclaimer:** This project is for educational and research purposes only. It is **not intended for clinical or medical diagnosis**.

---

# 🚀 Features

* 📤 Upload Chest X-ray images
* 🤖 Pneumonia prediction using a CNN model
* 📊 Confidence score and prediction probabilities
* 🖼️ Image preview after upload
* ⚡ Fast inference with Flask REST API
* 🧠 Transfer Learning using MobileNetV2
* 🔍 Image preprocessing using OpenCV (CLAHE + Gaussian Blur)
* 🌐 Responsive frontend interface
* 🔄 Simulation mode when trained model is unavailable

---

# 🏗️ Project Structure

```
Pneumonia-Detection/
│
├── backend/
│   ├── app.py
│   ├── inference.py
│   ├── model.py
│   └── models/
│       └── pneumonia_model.h5
│
├── frontend/
│   ├── index.html
│   ├── css/
│   ├── js/
│   └── static/
│
├── data/
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🧠 Model Architecture

* **Base Model:** MobileNetV2 (ImageNet Pretrained)
* Global Average Pooling
* Dense (256)
* Batch Normalization
* Dropout (0.5)
* Dense (128)
* Batch Normalization
* Dropout (0.3)
* Output Layer (Sigmoid)

---

# 🖼️ Image Preprocessing

Each X-ray image undergoes:

* Convert to Grayscale
* CLAHE Contrast Enhancement
* Gaussian Blur
* Resize to **224 × 224**
* Normalization to **[0,1]**

---

# 📦 Technologies Used

### Backend

* Python
* Flask
* Flask-CORS

### Deep Learning

* TensorFlow
* Keras
* MobileNetV2

### Image Processing

* OpenCV
* Pillow
* NumPy

### Visualization

* Matplotlib
* Scikit-learn

---

# 📥 Installation

Clone the repository

```bash
git clone https://github.com/your-username/Pneumonia-Detection.git

cd Pneumonia-Detection
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
cd backend

python app.py
```

Open your browser

```
http://localhost:5000
```

---

# 📡 API Endpoints

## Health Check

```
GET /api/health
```

---

## Model Information

```
GET /api/info
```

---

## Predict

```
POST /api/predict
```

Upload a Chest X-ray image using multipart/form-data.

---

# 📊 Output Example

```json
{
  "prediction": "PNEUMONIA",
  "confidence": 0.96,
  "pneumonia_probability": 0.96,
  "normal_probability": 0.04,
  "preprocessing": "OpenCV CLAHE + GaussianBlur",
  "inference_time_ms": 31.5
}
```

---

# 📁 Dataset

This project is designed to work with the **Kaggle Chest X-Ray (Pneumonia)** dataset.

Expected directory structure:

```
data/
└── chest_xray/
    ├── train/
    ├── val/
    └── test/
```

> **Note:** The dataset is not included in this repository because of its size.

---

# 📌 Future Improvements

* Grad-CAM Visualization
* Confusion Matrix
* ROC Curve
* Model Evaluation Dashboard
* PDF Prediction Report
* Docker Support
* Deployment on Render or Railway

---

# 📜 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Ashhad Ali**

Artificial Intelligence Engineering Student

Passionate about AI, Computer Vision, and Deep Learning.

---

⭐ If you found this project helpful, consider giving it a star on GitHub!
