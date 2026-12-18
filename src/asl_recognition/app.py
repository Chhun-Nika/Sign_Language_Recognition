"""Streamlit interface for the ResNet50 ASL alphabet classifier."""

from __future__ import annotations

import hashlib
import time
import threading
from io import BytesIO
from pathlib import Path

import av
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from streamlit_webrtc import webrtc_streamer

from asl_recognition.data.dataset import CLASS_NAMES
from asl_recognition.predict import predict_resnet50_frame, predict_resnet50_image

st.set_page_config(page_title="ASL Alphabet Recognition", page_icon="🤟", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Google+Sans+Flex:opsz,wght@6..144,100..1000&display=swap');
    .stDeployButton {display: none;}
    div[data-testid="stToolbar"] {display: none !important;}
    header[data-testid="stHeader"] {display: none !important;}
    .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p,
    .stApp label, .stApp button, .stApp input,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMetricValue"],
    .stApp [data-testid="stMetricLabel"] {
        font-family: 'Google Sans Flex', sans-serif;
    }
    .stApp h1 {
        margin-top: 0 !important;
        margin-bottom: 0.25rem !important;
        font-size: 2rem !important;
        text-align: center;
    }
    .stApp h3 { font-size: 1.125rem !important; }
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #FFFFFF !important;
    }
    .title-block {
        margin: 0 0 3rem;
        text-align: center;
    }
    .title-block h1 {
        margin: 0 !important;
        line-height: 1.1;
    }
    .app-description {
        margin: 0;
        color: #6B7280;
        line-height: 1.2;
    }
    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"] {
        max-width: 1500px !important;
        padding-left: 12rem !important;
        padding-right: 12rem !important;
        padding-top: 1rem !important;
        padding-bottom: 0.5rem !important;
    }
    @media (max-width: 1100px) {
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"] {
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }
    }
    @media (max-width: 700px) {
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #E5E5E5 !important;
        border-radius: 14px !important;
        background-color: #FFFFFF !important;
        padding: 18px 20px;
    }
    .prediction-empty {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        height: 500px;
        min-height: 500px;
        color: #6B7280;
        text-align: center !important;
    }
    [data-testid="stImage"] {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        height: 320px !important;
        min-height: 320px !important;
        max-height: 320px !important;
        overflow: hidden;
        border-radius: 10px;
        background: #F8F8F8;
    }
    [data-testid="stImage"] img {
        width: 100% !important;
        height: 100% !important;
        object-fit: contain !important;
    }
    [data-testid="stFileUploader"] {
        margin-top: 0.75rem !important;
    }
    .image-placeholder {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        height: 320px;
        box-sizing: border-box;
        border: 1px solid #E5E5E5;
        border-radius: 10px;
        background: #F8F8F8;
        color: #6B7280;
        text-align: center;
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


class LivePredictionWorker:
    """Run webcam inference off the WebRTC frame callback thread."""

    def __init__(self, model: tf.keras.Model, interval_seconds: float = 0.4) -> None:
        self._model = model
        self._interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stop_event = threading.Event()
        self._latest_frame: av.VideoFrame | None = None
        self._predictions: list[tuple[str, float]] | None = None
        self._last_prediction_at = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def submit(self, frame: av.VideoFrame) -> None:
        """Keep only the newest frame so slow inference never queues old frames."""
        if self._stop_event.is_set():
            return
        with self._lock:
            self._latest_frame = frame
        self._frame_ready.set()

    def latest_predictions(self) -> list[tuple[str, float]] | None:
        with self._lock:
            return self._predictions

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_ready.wait(timeout=0.25):
                continue

            wait_for = self._interval_seconds - (time.monotonic() - self._last_prediction_at)
            if wait_for > 0 and self._stop_event.wait(wait_for):
                break
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None
                self._frame_ready.clear()
                if frame is not None:
                    self._last_prediction_at = time.monotonic()

            if frame is None:
                continue

            try:
                rgb_frame = frame.to_ndarray(format="rgb24")
                predictions = predict_resnet50_frame(self._model, rgb_frame, top_k=5)
            except (ValueError, tf.errors.InvalidArgumentError):
                predictions = None

            with self._lock:
                self._predictions = predictions


st.markdown(
    '<div class="title-block"><h1>ASL Alphabet Recognition</h1>'
    '<p class="app-description">Upload a hand sign image or test with web cam to see the model\'s predicted letter</p></div>',
    unsafe_allow_html=True,
)

try:
    classifier = load_model(str(DEFAULT_CHECKPOINT))
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

if "uploaded_predictions" not in st.session_state:
    st.session_state.uploaded_predictions = None
if "uploaded_image_signature" not in st.session_state:
    st.session_state.uploaded_image_signature = None

def make_image_preview(image_bytes: bytes) -> Image.Image:
    """Fit the full upload inside a fixed 3:2 preview canvas without cropping."""
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    canvas_size = (1200, 800)
    fitted = ImageOps.contain(
        image,
        canvas_size,
        method=Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", canvas_size, "#F8F8F8")
    offset = (
        (canvas_size[0] - fitted.width) // 2,
        (canvas_size[1] - fitted.height) // 2,
    )
    canvas.paste(fitted, offset)
    return canvas


def process_live_frame(frame: av.VideoFrame) -> av.VideoFrame:
    """Submit frames for asynchronous inference and pass the preview through."""
    if live_worker is not None:
        live_worker.submit(frame)
    return frame


left_card, right_card = st.columns(2, gap="medium")

with left_card:
    with st.container(border=True, height=610, key="image-card"):
        st.subheader("Hand-sign image")
        image_source = st.radio(
            "Image source",
            options=("Upload image", "Live webcam"),
            horizontal=True,
            label_visibility="collapsed",
        )
        if image_source == "Live webcam":
            live_worker = st.session_state.get("live_prediction_worker")
            if live_worker is None or live_worker.stopped:
                live_worker = LivePredictionWorker(classifier)
                st.session_state.live_prediction_worker = live_worker
        else:
            live_worker = st.session_state.pop("live_prediction_worker", None)
            if live_worker is not None:
                live_worker.stop()
        image_bytes = None

        if image_source == "Upload image":
            preview_slot = st.empty()
            uploaded_image = st.file_uploader(
                "Choose image",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=False,
                label_visibility="collapsed",
            )
            if uploaded_image is not None:
                image_bytes = uploaded_image.getvalue()
                signature = hashlib.sha256(image_bytes).hexdigest()
                if signature != st.session_state.uploaded_image_signature:
                    st.session_state.uploaded_image_signature = signature
                    st.session_state.uploaded_predictions = None
                preview_slot.image(
                    make_image_preview(image_bytes),
                    caption="Uploaded image",
                    use_container_width=True,
                )
            else:
                st.session_state.uploaded_predictions = None
                st.session_state.uploaded_image_signature = None
                preview_slot.markdown(
                    '<div class="image-placeholder">Upload a JPG or PNG image to preview it here.</div>',
                    unsafe_allow_html=True,
                )

            predict_clicked = st.button(
                "Predict letter",
                type="primary",
                use_container_width=True,
                disabled=image_bytes is None,
            )
            if predict_clicked and image_bytes is not None:
                with st.spinner("Predicting..."):
                    try:
                        st.session_state.uploaded_predictions = predict_resnet50_image(
                            classifier, image_bytes, top_k=5
                        )
                    except (ValueError, tf.errors.InvalidArgumentError) as error:
                        st.session_state.uploaded_predictions = None
                        st.error(f"Could not process this image: {error}")
        else:
            st.caption("Allow camera access when your browser asks. Results update in the card beside the preview.")
            webrtc_streamer(
                key="asl-live-camera",
                video_frame_callback=process_live_frame,
                media_stream_constraints={"video": True, "audio": False},
            )


@st.fragment(run_every="500ms" if image_source == "Live webcam" else None)
def render_prediction_card() -> None:
    """Show upload predictions or refresh the live webcam scores periodically."""
    with st.container(border=True, height=610, key="prediction-card"):
        st.subheader("Prediction result")
        if image_source == "Live webcam":
            predictions = live_worker.latest_predictions() if live_worker else None
            if predictions is None:
                st.info("Start the webcam to see live predictions here.")
        else:
            predictions = st.session_state.uploaded_predictions
            if predictions is None:
                st.markdown(
                    '<div class="prediction-empty">Your prediction will appear here after you upload an image and select Predict letter.</div>',
                    unsafe_allow_html=True,
                )

        if predictions:
            best_label, best_score = predictions[0]
            st.metric(f"Predicted letter: {best_label}", f"{best_score:.1%}")
            st.markdown("**Top predictions**")
            st.dataframe(
                {
                    "Letter": [label for label, _ in predictions],
                    "Softmax score": [f"{score:.2%}" for _, score in predictions],
                },
                hide_index=True,
                use_container_width=True,
            )
            st.caption("Softmax scores are not calibrated probabilities.")


with right_card:
    render_prediction_card()
