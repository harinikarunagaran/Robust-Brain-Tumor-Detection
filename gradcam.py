import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import glob
# --------------------------------------------------
# 1. LOAD MODEL
# --------------------------------------------------
model = tf.keras.models.load_model("resnet50_brain_tumor.h5")
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]
# --------------------------------------------------
# 2. FIND LAST CONVOLUTIONAL LAYER
# --------------------------------------------------
last_conv_layer = None
for layer in reversed(model.layers):

    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer
        break
if last_conv_layer is None:
    raise Exception("No convolutional layer found!")
print("Grad-CAM layer:", last_conv_layer.name)
# --------------------------------------------------
# 3. GRAD-CAM FUNCTION
# --------------------------------------------------
def predict_and_gradcam(image_path):

    # Load image
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img, dtype=np.float32) / 255.0
    input_image = np.expand_dims(img_array, axis=0)


    # ----------------------------------------------
    # Create Grad-CAM model
    # ----------------------------------------------

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )


    # ----------------------------------------------
    # Calculate gradients
    # ----------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_image,
            training=False
        )

        predicted_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, predicted_index]


    grads = tape.gradient(
        class_score,
        conv_outputs
    )


    # ----------------------------------------------
    # Average gradients
    # ----------------------------------------------

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )


    conv_outputs = conv_outputs[0]


    # ----------------------------------------------
    # Generate heatmap
    # ----------------------------------------------

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()


    # ----------------------------------------------
    # Prediction details
    # ----------------------------------------------

    predicted_index = int(
        predicted_index.numpy()
    )

    predicted_label = class_names[
        predicted_index
    ]

    confidence = float(
        predictions[0][predicted_index].numpy()
    ) * 100


    # ----------------------------------------------
    # Resize heatmap
    # ----------------------------------------------

    heatmap_img = Image.fromarray(
        np.uint8(255 * heatmap)
    )

    heatmap_img = heatmap_img.resize(
        (224, 224)
    )


    # ----------------------------------------------
    # Save result
    # ----------------------------------------------

    os.makedirs(
        "static",
        exist_ok=True
    )

    result_path = os.path.join(
        "static",
        "gradcam_result.png"
    )


    plt.figure(
        figsize=(10, 4)
    )


    # Original MRI
    plt.subplot(
        1,
        2,
        1
    )

    plt.imshow(img)

    plt.title(
        "Original MRI"
    )

    plt.axis("off")


    # Grad-CAM
    plt.subplot(
        1,
        2,
        2
    )

    plt.imshow(img)

    plt.imshow(
        heatmap_img,
        cmap="jet",
        alpha=0.45
    )

    plt.title(
        "Grad-CAM: "
        + predicted_label
        + " ("
        + str(round(confidence, 2))
        + "%)"
    )

    plt.axis("off")


    plt.tight_layout()


    plt.savefig(
        result_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    print(
        "Predicted class:",
        predicted_label
    )

    print(
        "Confidence:",
        round(confidence, 2),
        "%"
    )

    print(
        "Grad-CAM saved at:",
        result_path
    )

    return (
        predicted_label,
        round(confidence, 2),
        result_path
    )


# --------------------------------------------------
# 4. FIND A CORRECTLY PREDICTED GLIOMA IMAGE
# --------------------------------------------------

image_files = glob.glob(
    "Dataset/Testing/glioma/*"
)

if len(image_files) == 0:

    print(
        "No glioma MRI image found!"
    )

else:

    selected_image = None

    print(
        "\nSearching for a correctly predicted glioma image..."
    )


    for image_path in image_files:

        try:

            img = Image.open(
                image_path
            ).convert("RGB")

            img = img.resize(
                (224, 224)
            )

            img_array = (
                np.array(
                    img,
                    dtype=np.float32
                ) / 255.0
            )

            input_image = np.expand_dims(
                img_array,
                axis=0
            )


            prediction = model.predict(
                input_image,
                verbose=0
            )

            predicted_index = np.argmax(
                prediction[0]
            )

            predicted_label = class_names[
                predicted_index
            ]


            if predicted_label == "glioma":

                selected_image = image_path

                print(
                    "Correctly predicted glioma image found!"
                )

                print(
                    "Image:",
                    selected_image
                )

                break


        except Exception as e:

            print(
                "Skipped image:",
                image_path
            )

            print(e)


    # --------------------------------------------------
    # 5. IF NO CORRECT IMAGE FOUND, USE FIRST IMAGE
    # --------------------------------------------------

    if selected_image is None:

        selected_image = image_files[0]

        print(
            "No correctly predicted glioma image found."
        )

        print(
            "Using first glioma image instead."
        )


    # --------------------------------------------------
    # 6. GENERATE GRAD-CAM
    # --------------------------------------------------

    print(
        "\nTesting image:",
        selected_image
    )

    predict_and_gradcam(
        selected_image
    )