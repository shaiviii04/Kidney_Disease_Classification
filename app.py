import os
import io
import base64
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Config ───────────────────────────────────────────────────────────────
MODEL_PATH   = "resnet_roi_correct.keras"   # place your model file here
CLASS_NAMES  = ["Cyst", "Normal", "Stone", "Tumor"]
IMG_SIZE     = (224, 224)

# ── Load model once at startup ───────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# find last conv layer
LAST_CONV = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        LAST_CONV = layer.name
        print(f"Last conv layer: {LAST_CONV}")
        break

# verify
print("All layer names (last 10):")
for layer in model.layers[-10:]:
    print(f"  {layer.name} — {type(layer).__name__}")

#LAST_CONV = None for layer in reversed(model.layers): if isinstance(layer, tf.keras.layers.Conv2D): 
#LAST_CONV = layer.name break print(f"Model loaded. Last conv layer: {LAST_CONV}")

def make_gradcam_heatmap(img_array):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(LAST_CONV).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model({"input_layer_1": img_array}, training=False)

        preds = tf.squeeze(predictions[0])
        class_idx = tf.argmax(preds).numpy()
        class_score = preds[class_idx]


    grads = tape.gradient(class_score, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), predictions[0].numpy()

# ── Grad-CAM ─────────────────────────────────────────────────────────────
# def make_gradcam_heatmap(img_array):
#     grad_model = tf.keras.models.Model(
#         inputs  = model.inputs,
#         outputs = [model.get_layer(LAST_CONV).output, model.output]
#     )
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(img_array)
#         # tape.watch(conv_outputs)    
#         pred_class = tf.argmax(predictions[0])
#         class_score = tf.gather(predictions[0], pred_class)

#     grads        = tape.gradient(class_score, conv_outputs)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     conv_outputs = conv_outputs[0]
#     heatmap      = conv_outputs @ pooled_grads[..., tf.newaxis]
#     heatmap      = tf.squeeze(heatmap)
#     heatmap      = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    
#     return heatmap.numpy(), predictions[0].numpy()


def gradcam_crop(orig_rgb, padding=20):
    """Generate heatmap, crop ROI, return (roi, heatmap_overlay, pred_probs)"""
    img_resized = cv2.resize(orig_rgb, IMG_SIZE)
    img_array   = preprocess_input(
        np.expand_dims(img_resized.astype("float32"), 0))

    heatmap, probs = make_gradcam_heatmap(img_array)

    # resize heatmap to original
    h, w = orig_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # replace everything from heatmap_norm to overlay with this:
    # heatmap_uint8 = np.uint8(255 * (heatmap_resized - heatmap_resized.min()) / 
    #                      (heatmap_resized.max() - heatmap_resized.min() + 1e-8))
    # heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_INFERNO)
    # heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    # if heatmap_color.shape != orig_rgb.shape:
    #     heatmap_color = cv2.resize(heatmap_color, (orig_rgb.shape[1], orig_rgb.shape[0]))
    # overlay = (0.3 * orig_rgb + 0.7 * heatmap_color).astype(np.uint8)
    # colourised overlay for display

    heatmap_norm  = np.uint8(255 * heatmap_resized)
    clahe         = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    heatmap_norm  = clahe.apply(heatmap_norm)

    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_INFERNO)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (0.4 * orig_rgb + 0.6 * heatmap_color).astype(np.uint8)

    # bounding box from top-40% activations
    thresh = np.percentile(heatmap_resized, 60)
    binary = (heatmap_resized >= thresh).astype(np.uint8)
    coords = np.argwhere(binary)

    if len(coords) == 0:
        roi = cv2.resize(orig_rgb, IMG_SIZE)
    else:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(h, y_max + padding)
        x_max = min(w, x_max + padding)
        roi   = orig_rgb[y_min:y_max, x_min:x_max]
        roi   = cv2.resize(roi, IMG_SIZE)

    return roi, overlay, probs


def img_to_b64(arr):
    pil = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ── Routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file  = request.files["file"]
    img   = Image.open(file.stream).convert("RGB")
    orig  = np.array(img)

    # run pipeline
    roi, overlay, probs = gradcam_crop(orig)

    # final prediction on ROI
    roi_input  = preprocess_input(
        np.expand_dims(roi.astype("float32"), 0))
    final_pred = model.predict(roi_input, verbose=0)[0]
    pred_idx   = int(np.argmax(final_pred))

    return jsonify({
        "prediction"  : CLASS_NAMES[pred_idx],
        "confidence"  : float(final_pred[pred_idx]),
        "probabilities": {
            CLASS_NAMES[i]: float(final_pred[i]) for i in range(4)
        },
        "original_b64": img_to_b64(orig),
        "heatmap_b64" : img_to_b64(overlay),
        "roi_b64"     : img_to_b64(roi),
    })


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
