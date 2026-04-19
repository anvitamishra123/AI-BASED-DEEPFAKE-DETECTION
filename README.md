# 🔍 AI-Based DeepFake Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

A **Convolutional Neural Network (CNN)** based system to detect deepfake face images.  
Built with **PyTorch + EfficientNet** and served via a **Flask REST API + Web UI**.

---

## 📌 Features
- ✅ CNN model using EfficientNet-B0 (Transfer Learning)
- ✅ Flask web interface with drag & drop image upload
- ✅ REST API endpoint for programmatic access
- ✅ Real-time confidence scoring
- ✅ Supports JPG, PNG, WEBP

---

## 🗂️ Project Structure

```
deepfake-detection/
├── app.py                  # Flask app + REST API
├── train.py                # Model training script
├── model/
│   ├── cnn_model.py        # EfficientNet-B0 CNN architecture
│   ├── predict.py          # Inference / prediction logic
│   └── deepfake_model.pth  # Saved weights (after training)
├── templates/
│   └── index.html          # Web UI
├── static/
│   ├── css/style.css
│   └── js/main.js
├── dataset/                # Place your dataset here
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   └── val/
│       ├── real/
│       └── fake/
├── uploads/                # Uploaded images (auto-created)
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Train the model
#    Add images to dataset/train/real  and  dataset/train/fake
python train.py

# 5. Run the Flask app
python app.py

# 6. Open browser
#    http://127.0.0.1:5000
```

---

## 🔌 REST API

**POST** `/api/predict`

```bash
curl -X POST http://localhost:5000/api/predict \
     -F "image=@path/to/face.jpg"
```

Response:
```json
{
  "success": true,
  "label": "FAKE",
  "confidence": 94.37,
  "probabilities": {
    "REAL": 5.63,
    "FAKE": 94.37
  },
  "device_used": "cpu"
}
```

**GET** `/api/health`
```json
{ "status": "ok", "message": "DeepFake Detection API is running." }
```

---

## 📊 Dataset

Use any of the following publicly available datasets:

| Dataset | Link |
|---------|------|
| FaceForensics++ | https://github.com/ondyari/FaceForensics |
| DFDC (Kaggle)   | https://www.kaggle.com/c/deepfake-detection-challenge |
| Celeb-DF        | https://github.com/yuezunli/celeb-deepfakeforensics |

Place images in `dataset/train/real/`, `dataset/train/fake/`, etc.

---

## 🧠 Model Architecture

```
Input Image (224×224×3)
      ↓
EfficientNet-B0 (ImageNet pretrained backbone)
      ↓
Dropout (0.4) → Linear(1280→256) → ReLU → Dropout(0.3) → Linear(256→2)
      ↓
Softmax → [P(REAL), P(FAKE)]
```

---

## 👨‍💻 Tech Stack

| Technology | Purpose |
|-----------|---------|
| Python 3.10+ | Core language |
| PyTorch + torchvision | Deep learning framework |
| EfficientNet-B0 | CNN backbone (transfer learning) |
| Flask | Web framework + REST API |
| Pillow | Image preprocessing |

---

## 📄 License

MIT License — free to use for academic projects.
