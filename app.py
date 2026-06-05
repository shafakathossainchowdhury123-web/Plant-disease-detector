from flask import Flask, render_template, request, redirect, send_from_directory
import numpy as np
import json
import uuid
import os
import tensorflow as tf

 
# App
 
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploadimages")

 
# Model files
 
HG_DIR = os.path.join(BASE_DIR, "HG")

WEIGHTS_PATH = os.path.join(HG_DIR, "plant_disease_weights.weights.h5")
LABEL_PATH = os.path.join(HG_DIR, "class_indices.json")
INFO_PATH = os.path.join(BASE_DIR, "plant_disease.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


IMG_SIZE = 224
NUM_CLASSES = 38

base_model = tf.keras.applications.MobileNetV2(
    weights=None,
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])

 
# Weights
 
model.load_weights(WEIGHTS_PATH)

 
# Labels
 
with open(LABEL_PATH, "r", encoding="utf-8") as f:
    class_indices = json.load(f)

class_indices = {int(k): v for k, v in class_indices.items()}

 
with open(INFO_PATH, "r", encoding="utf-8") as f:
    disease_info_list = json.load(f)


disease_info = {item["name"]: item for item in disease_info_list}

 
# Home page
 
@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")


# image uploading 

@app.route("/uploadimages/<filename>")
def uploaded_images(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

 
# Preprocess
 
def preprocess_image(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    img = tf.keras.utils.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    return img

 
# Predict
 
def predict(image_path):
    img = preprocess_image(image_path)

    predictions = model.predict(img, verbose=0)

    index = int(np.argmax(predictions))
    confidence = float(np.max(predictions)) * 100

    label = class_indices.get(index, "Unknown")

    info = disease_info.get(label, {
        "cause": "Information not available",
        "cure": "Information not available"
    })

    return {
        "name": label,
        "confidence": round(confidence, 2),
        "cause": info["cause"],
        "cure": info["cure"]
    }

 
# Upload
 
@app.route("/upload/", methods=["POST"])
def upload():
    if "img" not in request.files:
        return redirect("/")

    image = request.files["img"]

    filename = f"{uuid.uuid4().hex}_{image.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    image.save(filepath)

    prediction = predict(filepath)

    return render_template(
        "home.html",
        result=True,
        imagepath=f"/uploadimages/{filename}",
        prediction=prediction
    )

 # Run
 
if __name__ == "__main__":
    app.run(debug=True)