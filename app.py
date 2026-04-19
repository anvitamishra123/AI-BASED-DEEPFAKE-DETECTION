"""
Flask Web App + REST API — DeepFake Detection System
=====================================================
Endpoints:
  GET  /                    → Web UI
  POST /predict             → Form upload (returns rendered result page)
  POST /api/predict         → REST API (returns JSON)
  GET  /api/health          → Health check
"""

import os
import uuid
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from model.predict import predict_image

# ── App Setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload limit
app.config["UPLOAD_FOLDER"]      = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload(file):
    ext      = secure_filename(file.filename).rsplit(".", 1)[-1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    path     = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)
    return path, filename


# ── Web UI Routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_web():
    if "image" not in request.files:
        return render_template("index.html", error="No file part in the request.")

    file = request.files["image"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template("index.html", error="Allowed types: PNG, JPG, JPEG, WEBP.")

    path, filename = save_upload(file)

    try:
        result = predict_image(path)
    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {str(e)}")

    return render_template(
        "index.html",
        result=result,
        image_url=f"/uploads/{filename}",
    )


# ── REST API Routes ────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API Endpoint
    Request : multipart/form-data with field 'image'
    Response: JSON with label, confidence, probabilities
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file provided."}), 400

    file = request.files["image"]
    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Invalid file type."}), 400

    path, _ = save_upload(file)

    try:
        result = predict_image(path)
        return jsonify({"success": True, **result}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "DeepFake Detection API is running."}), 200


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting DeepFake Detection Server…")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)
