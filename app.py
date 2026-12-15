import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

# Configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "Flower_Final_EfficientNet.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
DEFAULT_CLASSES = ["frangipani", "hibiscus", "lotus", "marigold", "rose"]
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="Flower Classification Using Deep Learning",
    page_icon="🌸",
    layout="wide",
)

# Original layout with dark background and light/mint/amber font colors
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b141a;
            color: #e2e8f0;
        }
        header[data-testid="stHeader"] {
            background-color: #0b141a;
            color: #cbd5e1;
        }
        [data-testid="stSidebar"] {
            background-color: #0e1820;
            color: #e2e8f0;
            border-right: 1px solid #1e313d;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] li {
            color: #ffffff;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }
        h1, h2, h3, h4 {
            color: #f8fafc !important;
        }
        .result-card {
            background-color: #101c24;
            border: 1px solid #1e313d;
            border-radius: 10px;
            padding: 1.25rem;
            margin-bottom: 1rem;
        }
        .metric-label {
            font-size: 0.9rem;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #101c24 !important;
            border: 1px dashed #2e4858 !important;
            border-radius: 12px !important;
            color: #e2e8f0 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #182935 !important;
            color: #e2e8f0 !important;
            border: 1px solid #2e4858 !important;
        }
        [data-testid="stFileUploader"] label,
        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small {
            color: #ffffff !important;
        }
        [data-testid="stAlert"] {
            background-color: #101c24 !important;
            border: 1px solid #1e313d !important;
            color: #ffffff !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] li {
            color: #ffffff !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_classification_model(model_path: Path):
    """Load the trained EfficientNetB0 model once and cache it."""
    if not model_path.is_file():
        return None, f"Model file not found at: `{model_path}`"
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        return model, None
    except Exception as exc:
        return None, f"Failed to load model: {exc}"


@st.cache_data
def load_class_names(class_path: Path):
    """Load the ordered class names from JSON, falling back to default order."""
    if class_path.is_file():
        try:
            with open(class_path, "r", encoding="utf-8") as f:
                names = json.load(f)
            if isinstance(names, list) and len(names) == 5:
                return names
        except Exception:
            pass
    return DEFAULT_CLASSES


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize to 224x224 with bilinear interpolation and return batch array."""
    rgb_image = image.convert("RGB")
    resized = rgb_image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def plot_probabilities(class_names: list[str], probabilities: np.ndarray, top_idx: int):
    """Create a clean horizontal bar chart of class probabilities."""
    bg = "#101c24"
    fig, ax = plt.subplots(figsize=(6.5, 3.8), facecolor=bg)
    ax.set_facecolor(bg)

    labels = [name.title() for name in class_names]
    scores = probabilities * 100.0
    colors = ["#b8f5d8" if i == top_idx else "#253947" for i in range(len(class_names))]

    bars = ax.barh(labels, scores, color=colors, height=0.55)
    ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=10, color="#e2e8f0")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", fontsize=10, color="#94a3b8")
    ax.set_title("Class Probability Distribution", fontsize=12, fontweight="bold", color="#f8fafc", pad=10)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#253947")
    ax.spines["bottom"].set_color("#253947")
    ax.tick_params(colors="#cbd5e1")

    plt.tight_layout()
    return fig


def main():
    st.title(" Flower Classification Using Deep Learning")
    st.markdown(
        "This application classifies flower images into five categories (**Frangipani**, **Hibiscus**, "
        "**Lotus**, **Marigold**, and **Rose**) using a fine-tuned **EfficientNetB0** convolutional neural network."
    )

    with st.sidebar:
        st.header("Project Information")
        st.markdown(
            """
            - **Model:** Fine-tuned EfficientNetB0
            - **Input Size:** 224 × 224 × 3 (RGB)
            - **Classes:** Frangipani, Hibiscus, Lotus, Marigold, Rose
            - **Test Accuracy:** 95.97% (429 / 447 images)
            """
        )
        st.divider()
        st.subheader("Important Notes")
        st.markdown(
            """
            1. **Confidence does not guarantee correctness.** A high probability score only reflects the model's
               relative certainty among the five trained classes.

            2. **Five-class scope:** This model only recognizes Frangipani, Hibiscus, Lotus, Marigold, and Rose.
               Other flowers or non-flower images will still be forced into one of these five classes.
            """
        )

    model, load_error = load_classification_model(MODEL_PATH)
    class_names = load_class_names(CLASS_NAMES_PATH)

    if load_error:
        st.error(load_error)
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload a flower image (JPG, JPEG, PNG, or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.markdown(
            "Please upload an image above to run classification. "
            "For best results, use a clear, well-lit photo where the flower is the main subject."
        )
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except (UnidentifiedImageError, OSError, Exception) as exc:
        st.error(f"Invalid or corrupted image file. Please upload a valid JPG, JPEG, PNG, or WEBP image. ({exc})")
        return

    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.subheader("Uploaded Image")
        st.image(image.convert("RGB"), use_container_width=True)

    with col2:
        st.subheader("Prediction Result")
        try:
            input_batch = preprocess_image(image)
            probabilities = model.predict(input_batch, verbose=0)[0]
            top_idx = int(np.argmax(probabilities))
            predicted_class = class_names[top_idx].title()
            confidence = float(probabilities[top_idx]) * 100.0
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown(
            f"""
            <div class="result-card">
                <div class="metric-label">Predicted Flower Class</div>
                <div class="metric-value">{predicted_class}</div>
                <div class="metric-label" style="margin-top: 0.75rem;">Confidence</div>
                <div class="metric-value" style="color: #f3c969;">{confidence:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig = plot_probabilities(class_names, probabilities, top_idx)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Note: Confidence does not guarantee correctness, and the model only recognizes "
            "Frangipani, Hibiscus, Lotus, Marigold, and Rose."
        )


if __name__ == "__main__":
    main()
