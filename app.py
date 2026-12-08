from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import cv2

app = Flask(__name__)

# ==============================
# LOAD TRAINED MODEL
# ==============================

model = tf.keras.models.load_model("resnet50_brain_tumor.h5")

# Class names
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==============================
# HOME PAGE
# ==============================

@app.route("/")
def home():
    return render_template("index.html")


# ==============================
# MRI ANALYSIS
# ==============================

@app.route("/analyze", methods=["POST"])
def analyze():

    # Check uploaded file
    if "mri_image" not in request.files:
        return "No MRI image uploaded!"

    file = request.files["mri_image"]

    if file.filename == "":
        return "Please select an MRI image!"

    # ==============================
    # SAVE UPLOADED IMAGE
    # ==============================

    image_filename = file.filename

    image_path = os.path.join(
        UPLOAD_FOLDER,
        image_filename
    )

    file.save(image_path)

    print("Uploaded image:", image_path)

    # ==============================
    # LOAD IMAGE
    # ==============================

    img = Image.open(image_path).convert("RGB")

    # Keep original image
    original_img = img.copy()

    # Resize for ResNet-50
    img = img.resize((224, 224))

    # Convert to array
    img_array = np.array(
        img,
        dtype=np.float32
    ) / 255.0

    # Add batch dimension
    input_image = np.expand_dims(
        img_array,
        axis=0
    )

    # ==============================
    # PREDICTION
    # ==============================

    predictions = model.predict(
        input_image,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    predicted_label = class_names[
        predicted_index
    ]

    confidence = float(
        predictions[0][predicted_index]
    ) * 100

    print(
        "Predicted class:",
        predicted_label
    )

    print(
        "Confidence:",
        round(confidence, 2),
        "%"
    )

    # ==============================
    # FIND LAST CONVOLUTIONAL LAYER
    # ==============================

    last_conv_layer = None

    for layer in reversed(model.layers):

        try:

            if len(layer.output.shape) == 4:

                last_conv_layer = layer
                break

        except Exception:
            pass

    if last_conv_layer is None:

        return "Convolutional layer not found!"

    print(
        "Grad-CAM layer:",
        last_conv_layer.name
    )

    # ==============================
    # CREATE GRAD-CAM MODEL
    # ==============================

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )

    # ==============================
    # CALCULATE GRADIENTS
    # ==============================

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_image
        )

        class_score = predictions[
            :,
            predicted_index
        ]

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    # ==============================
    # AVERAGE GRADIENTS
    # ==============================

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # ==============================
    # GENERATE HEATMAP
    # ==============================

    heatmap = conv_outputs @ (
        pooled_grads[..., tf.newaxis]
    )

    heatmap = tf.squeeze(
        heatmap
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap)
        + 1e-8
    )

    heatmap = heatmap.numpy()

    # ==============================
    # RESIZE HEATMAP
    # ==============================

    heatmap = cv2.resize(
        heatmap,
        (224, 224)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    # ==============================
    # APPLY COLOR MAP
    # ==============================

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Convert RGB image to NumPy
    original_array = np.array(
        img
    )

    # ==============================
    # CREATE GRAD-CAM OVERLAY
    # ==============================

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    # ==============================
    # SAVE GRAD-CAM RESULT
    # ==============================

    gradcam_filename = "gradcam_result.jpg"

    gradcam_path = os.path.join(
        UPLOAD_FOLDER,
        gradcam_filename
    )

    cv2.imwrite(
        gradcam_path,
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR
        )
    )

    print(
        "Grad-CAM saved:",
        gradcam_path
    )

    # ==============================
    # SEND RESULT TO HTML
    # ==============================

    return render_template(
        "index.html",

        prediction=predicted_label,

        confidence=round(
            confidence,
            2
        ),

        image_path=image_filename,

        gradcam_path=gradcam_filename
    )


# ==============================
# RUN FLASK APPLICATION
# ==============================

if __name__ == "__main__":

    app.run(
        debug=True
    )