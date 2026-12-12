import html
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="DigitSense", page_icon=":material/draw:", layout="wide")

from multi_digit_predict import predict_multiple_digits, number_to_words

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Kalam:wght@700&display=swap');
/* No fixed text or page colours, so light and dark themes both work */
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label { font-family: 'Atkinson Hyperlegible', sans-serif; }
.block-container { max-width: 1100px; padding-top: 3.5rem; }
.hero {
  background-color: rgba(128,128,128,.06);
  background-image: linear-gradient(rgba(100,130,200,.18) 1px, transparent 1px), linear-gradient(90deg, rgba(100,130,200,.18) 1px, transparent 1px);
  background-size: 24px 24px;
  border: 1px solid rgba(128,128,128,.4); border-left: 6px solid #FF4B4B; border-radius: 14px;
  padding: 24px 30px; margin-bottom: 18px;
}
.hero h1 { font-family: 'Kalam', cursive !important; font-size: clamp(1.8rem, 4vw, 3rem); margin: 0; padding: 0; }
.hero p { margin: 8px 0 0; font-size: 1.05rem; max-width: 65ch; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 22px; }
.steps div { border-top: 3px solid #FF4B4B; background: rgba(128,128,128,.09); border-radius: 0 0 10px 10px; padding: 12px 16px; }
.brand { display: flex; align-items: center; gap: 12px; font-family: 'Kalam', cursive; font-size: 1.5rem; margin-bottom: 14px; }
.tech { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.tech div { display: flex; align-items: center; gap: 8px; border: 1px solid rgba(128,128,128,.35); border-radius: 8px; padding: 8px; font-size: .85rem; }
.tech img { width: 22px; height: 22px; }
.boxes { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 12px; }
.boxes span { width: 58px; height: 72px; display: grid; place-items: center; border: 2px solid currentColor; border-radius: 6px; font-size: 2.6rem; font-weight: 700; }
.words { font-family: 'Kalam', cursive; font-size: 1.6rem; line-height: 1.4; }
[data-testid="stMetric"] { background: rgba(128,128,128,.09); border: 1px solid rgba(128,128,128,.35); border-radius: 10px; padding: 12px 14px; }
.stButton > button, .stDownloadButton > button { border-radius: 8px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("canvas_id", 0)


def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def recognize(bgr_image, source):
    """Run the model, save to history and return the result (or None)."""
    with st.spinner("Reading your handwriting..."):
        number, confidence = predict_multiple_digits(bgr_image)
    if not number:
        return None
    result = {"number": str(number), "confidence": float(confidence),
              "words": number_to_words(number)}
    st.session_state.prediction_history.append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Source": source,
        "Prediction": result["number"],
        "Confidence": f"{result['confidence']:.2f}%",
        "Words": result["words"],
    })
    return result


def show_result(result):
    if not result:
        return
    boxes = "".join(f"<span>{html.escape(c)}</span>" for c in result["number"])
    st.markdown(f'<div class="boxes">{boxes}</div>'
                f'<div class="words">{html.escape(str(result["words"]))}</div>',
                unsafe_allow_html=True)
    conf = result["confidence"]
    st.progress(min(max(conf / 100, 0.0), 1.0), text=f"Model confidence: {conf:.2f}%")
    if conf < 70:
        st.warning("The model is unsure. Write larger, with more space between digits, then try again.")


def load_upload(file):
    """Return an upright RGB image with any transparency filled with white."""
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image).convert("RGB")


def to_model_input(rgb_image):
    """Make dark writing on a white background, as the segmentation expects."""
    gray = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) < 127:
        gray = cv2.bitwise_not(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


ICONS = "https://cdn.jsdelivr.net/gh/devicons/devicon@2.16.0/icons"
TECH = [("Python", "python"), ("TensorFlow", "tensorflow"), ("OpenCV", "opencv"), ("Streamlit", "streamlit")]
LOGO_URL = "https://cdn.jsdelivr.net/gh/lucide-icons/lucide@0.453.0/icons/brain-circuit.svg"
LOGO = ('<span style="background:#FF4B4B;border-radius:10px;padding:8px;display:flex">'
        f'<img src="{LOGO_URL}" width="28" height="28" alt="" '
        'style="filter:brightness(0) invert(1)"></span>')

with st.sidebar:
    st.markdown(f'<div class="brand">{LOGO}<span>DigitSense</span></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", [":material/draw: Recognize", ":material/monitoring: Model performance"])
    st.divider()
    history = st.session_state.prediction_history
    st.metric("Predictions this session", len(history))
    if history:
        st.caption(f"Last result: {history[-1]['Prediction']}")
    with st.expander("Tips for better results", icon=":material/lightbulb:"):
        st.write("Write large, leave gaps between digits and use plain paper for photos.")
    st.divider()
    st.caption("Built with")
    logos = "".join(f'<div><img src="{ICONS}/{k}/{k}-original.svg" alt="">{n}</div>' for n, k in TECH)
    st.markdown(f'<div class="tech">{logos}</div>', unsafe_allow_html=True)

if page.endswith("Recognize"):
    hero("DigitSense",
         "A convolutional neural network reads the numbers you write, "
         "from a single 7 to a long one like 12345, and spells them out in words.")
    st.markdown('<div class="steps">'
                '<div><b>1. Write</b><br>Draw on the canvas or upload a photo.</div>'
                '<div><b>2. Recognize</b><br>The model reads your digits.</div>'
                '<div><b>3. Check</b><br>See the number, words and confidence.</div>'
                '</div>', unsafe_allow_html=True)

    draw_tab, upload_tab, history_tab = st.tabs([":material/draw: Draw", ":material/upload: Upload", ":material/history: History"])

    with draw_tab:
        pad, side = st.columns([3, 2], gap="large")
        with side:
            tool = st.radio("Tool", ["Pen", "Eraser"], horizontal=True)
            width = st.slider("Stroke width", 8, 32, 18)
            go = st.button("Recognize drawing", type="primary", use_container_width=True)
            if st.button("Clear canvas", use_container_width=True):
                st.session_state.canvas_id += 1
                st.session_state.pop("draw_result", None)
                st.rerun()
            st.caption("Leave a gap between digits and avoid overlapping them.")
        with pad:
            canvas = st_canvas(
                fill_color="rgba(255, 255, 255, 1)",
                stroke_width=width if tool == "Pen" else width * 2,
                stroke_color="#000000" if tool == "Pen" else "#FFFFFF",
                background_color="#FFFFFF",
                height=350,
                width=500,
                drawing_mode="freedraw",
                update_streamlit=True,
                return_image_data=True,
                key=f"digit_canvas_{st.session_state.canvas_id}",
            )
        if go:
            st.session_state.pop("draw_result", None)
            data = canvas.image_data
            # A blank canvas has no visible dark pixels
            if data is None or not np.any((data[:, :, 3] > 0) & (data[:, :, 0] < 128)):
                st.warning("The canvas is empty. Draw a number first.")
            else:
                bgr = cv2.cvtColor(data.astype("uint8"), cv2.COLOR_RGBA2BGR)
                result = recognize(bgr, "Drawing")
                if result:
                    st.session_state.draw_result = result
                else:
                    st.warning("No digit detected. Please draw again.")
        show_result(st.session_state.get("draw_result"))

    with upload_tab:
        file = st.file_uploader("Photo or scan of a handwritten number", type=["png", "jpg", "jpeg"])
        if file is not None:
            left, right = st.columns(2, gap="large")
            image = load_upload(file)
            with left:
                st.image(image, caption="Your image", use_container_width=True)
            with right:
                file_key = (file.name, file.size)
                if st.button("Recognize image", type="primary"):
                    result = recognize(to_model_input(image), "Upload")
                    st.session_state.upload_result = (file_key, result)
                    if not result:
                        st.warning("No digit detected. Try a sharper photo with plain paper.")
                saved = st.session_state.get("upload_result")
                if saved and saved[0] == file_key:
                    show_result(saved[1])

    with history_tab:
        history = st.session_state.prediction_history
        if history:
            table = pd.DataFrame(history)
            st.dataframe(table, use_container_width=True, hide_index=True)
            a, b = st.columns(2)
            a.download_button("Download CSV", table.to_csv(index=False),
                              "predictions.csv", "text/csv", use_container_width=True)
            if b.button("Clear history", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()
        else:
            st.info("No predictions yet. Draw or upload a number to start.")

else:
    hero("Model Performance", "Training curves and test results for the CNN.")

    m1, m2 = st.columns(2)
    m1.metric("Test accuracy", "99.10%")
    m2.metric("Test loss", "0.0392")

    def show_graph(path, caption):
        if os.path.exists(path):
            st.image(path, caption=caption, use_container_width=True)
        else:
            st.info(f"Graph not found: {path}")

    curves_tab, matrix_tab = st.tabs([":material/show_chart: Training curves", ":material/grid_on: Confusion matrix"])
    with curves_tab:
        g1, g2 = st.columns(2)
        with g1:
            show_graph("results/accuracy_graph.png", "Training and validation accuracy")
        with g2:
            show_graph("results/loss_graph.png", "Training and validation loss")
    with matrix_tab:
        st.write("Rows and columns compare true digits with predicted ones, showing which get confused.")
        show_graph("results/confusion_matrix.png", "CNN confusion matrix")