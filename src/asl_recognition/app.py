"""Streamlit interface for the ResNet50 ASL alphabet classifier."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import tensorflow as tf

from asl_recognition.data.dataset import CLASS_NAMES
from asl_recognition.predict import predict_resnet50_image

st.set_page_config(page_title="ASL Alphabet Recognition", page_icon="🤟")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Google+Sans+Flex:opsz,wght@6..144,100..1000&display=swap');
    .stDeployButton {display: none;}
    .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p,
    .stApp label, .stApp button, .stApp input,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMetricValue"],
    .stApp [data-testid="stMetricLabel"] {
        font-family: 'Google Sans Flex', sans-serif;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "models" / "asl-alphabet" / "experiment-005-resnet50.keras"
)


@st.cache_resource(show_spinner="Loading the ResNet50 model...")
def load_model(checkpoint_path: str) -> tf.keras.Model:
    """Load the selected model once and reuse it between Streamlit reruns."""
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint}. Train or copy the "
            "Experiment 005 ResNet50 checkpoint to the project's models directory."
        )

    model = tf.keras.models.load_model(checkpoint, compile=False)
    output_classes = model.output_shape[-1]
    if output_classes != len(CLASS_NAMES):
        raise ValueError(
            f"Expected an A–Z model with {len(CLASS_NAMES)} outputs; "
            f"the selected checkpoint has {output_classes}."
        )
    return model


st.title("ASL Alphabet Recognition")
st.write(
    "Upload a single hand-sign image to see the model's top predictions. "
    "This first version uses the ResNet50 Experiment 005 checkpoint."
)

try:
    classifier = load_model(str(DEFAULT_CHECKPOINT))
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

uploaded_image = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png"], accept_multiple_files=False
)

if uploaded_image is not None:
    image_bytes = uploaded_image.getvalue()
    left, right = st.columns([1, 1])

    with left:
        st.image(image_bytes, caption="Uploaded image", use_container_width=True)

    with right:
        if st.button("Predict letter", type="primary"):
            try:
                predictions = predict_resnet50_image(classifier, image_bytes, top_k=5)
            except (ValueError, tf.errors.InvalidArgumentError) as error:
                st.error(f"Could not process this image: {error}")
            else:
                best_label, best_score = predictions[0]
                st.subheader(f"Prediction: {best_label}")
                st.metric("Top score", f"{best_score:.1%}")
                st.caption("Scores are softmax outputs and are not calibrated probabilities.")
                st.dataframe(
                    {
                        "Letter": [label for label, _ in predictions],
                        "Softmax score": [f"{score:.2%}" for _, score in predictions],
                    },
                    hide_index=True,
                    use_container_width=True,
                )
