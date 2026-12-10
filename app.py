import streamlit as st

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

st.markdown("""
<style>
    /* Adapt the app to Streamlit's selected theme */
    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
    }

    h1, h2, h3 {
        color: var(--text-color);
        font-weight: 700;
    }

    div.stButton > button {
        background-color: var(--primary-color);
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
    }

    div.stButton > button:hover {
        opacity: 0.85;
        color: white;
        border: none;
    }

    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid var(--border-color);
    }
</style>
""", unsafe_allow_html=True)

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas


# --------------------------------
# Sidebar Navigation
# --------------------------------

st.sidebar.title("🔢 Digit Recognition")

page = st.sidebar.radio(
    "Navigation",
    [
        "✍️ Digit Recognition",
        "📊 Model Performance"
    ]
)
if page == "✍️ Digit Recognition":
    
    st.markdown("""
    <div style="
        background: var(--secondary-background-color);
        padding: 25px;
        border-radius: 15px;
        border: 1px solid var(--border-color);
        margin-bottom: 25px;
    ">
        <h1 style="margin-bottom: 8px;">
            🔢 Handwritten Digit Recognition
        </h1>
        <p style="font-size: 16px; margin-bottom: 0;">
            Welcome! Draw or upload a handwritten digit from 0 to 9.
            Our CNN model will analyse your input and predict the digit.
        </p>
    </div>
    """, unsafe_allow_html=True)


    st.divider()

    # --------------------------------
    # 2. Load Trained CNN Model
    # --------------------------------

    @st.cache_resource
    def load_model():
        return tf.keras.models.load_model(
            "models/handwritten_digit_cnn.keras"
        )

    model = load_model()

    # --------------------------------
    # 3. Drawing Canvas
    # --------------------------------

    st.subheader("✍️ Draw Your Digit")

    col1, col2 = st.columns([2, 1])

    with col1:
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 1)",
            stroke_width=18,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            update_streamlit=True,
            return_image_data=True,
            key="digit_canvas"
        )

    
    with col2:
        st.markdown("""
        <div style="
            background: var(--secondary-background-color);
            padding: 20px;
            border-radius: 12px;
            border: 1px solid var(--border-color);
        ">
            <h3>📝 How to Use</h3>
            <p>1. Draw a single digit from 0 to 9.</p>
            <p>2. Use your mouse inside the canvas.</p>
            <p>3. Keep your digit clear and centred.</p>
            <p>4. Click Predict Digit to see the result.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.info("Supported digits: 0–9")

    # --------------------------------
    # 4. Image Preprocessing
    # --------------------------------

    def preprocess_image(image_data):

        # Convert canvas data into a PIL image
        image = Image.fromarray(
            image_data.astype("uint8")
        ).convert("L")

        # Invert colors: black background, white digit
        image = ImageOps.invert(image)

        # Find the digit boundaries
        bbox = image.getbbox()

        if bbox is None:
            return None

        image = image.crop(bbox)

        # Resize digit while maintaining proportions
        image.thumbnail((20, 20), Image.Resampling.LANCZOS)

        # Create a 28x28 black image
        final_image = Image.new("L", (28, 28), 0)

        # Place digit in the center
        x = (28 - image.width) // 2
        y = (28 - image.height) // 2

        final_image.paste(image, (x, y))

        # Normalize pixel values
        image_array = np.array(final_image).astype("float32") / 255.0

        # Reshape for CNN input
        image_array = image_array.reshape(1, 28, 28, 1)

        return image_array


    # --------------------------------
    # 5. Prediction History Initialization
    # --------------------------------

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    # --------------------------------
    # 6. Prediction
    # --------------------------------

    if st.button("🔍 Predict Digit", type="primary"):

        if canvas_result.image_data is None:
            st.warning("Please draw a digit first.")

        else:

            processed_image = preprocess_image(
                canvas_result.image_data
            )

            if processed_image is None:
                st.warning("Please draw a digit before predicting.")

            else:

                # Generate prediction
                predictions = model.predict(
                    processed_image,
                    verbose=0
                )

                predicted_digit = int(
                    np.argmax(predictions[0])
                )

                confidence = float(
                    np.max(predictions[0]) * 100
                )

                # Save prediction in history
                st.session_state.prediction_history.append({
                    "Prediction": predicted_digit,
                    "Confidence": f"{confidence:.2f}%"
                })

                # Display prediction
                st.divider()
                
                st.markdown("### 🎯 Prediction Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.metric(
                        label="Predicted Digit",
                        value=f" {predicted_digit}"
                    )

                with result_col2:
                    st.metric(
                        label="Model Confidence",
                        value=f"{confidence:.2f}%"
                    )

                st.progress(
                    confidence / 100,
                    text=f"Confidence: {confidence:.2f}%"
                )


                # Show probability distribution for all digits
                st.subheader("📊 Prediction Probability for Each Digit")

                st.bar_chart(
                    predictions[0],
                    x_label="Digit",
                    y_label="Probability"
                )

                st.success(
                    f"The model predicts that your digit is {predicted_digit}!"
                )

                # Display processed image
                st.subheader("Processed Image")

                display_image = processed_image[0, :, :, 0]

                st.image(
                    display_image,
                    caption="28 × 28 image given to CNN",
                    width=180
                )

    # --------------------------------
    # Image Upload and Prediction
    # --------------------------------

    st.divider()

    
    st.markdown("### 📤 Upload Your Handwritten Digit")

    st.write(
        "Have a handwritten digit saved on your device? "
        "Upload it here and let our CNN model recognize it."
    )

    st.caption("Supported formats: PNG, JPG, JPEG")


    st.write(
        "Upload an image containing a single handwritten digit "
        "between 0 and 9."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        uploaded_image = Image.open(uploaded_file).convert("RGB")

        st.image(
            uploaded_image,
            caption="Uploaded Image",
            width=250
        )

        if st.button("🔍 Predict Uploaded Image"):

            # Convert image to grayscale
            gray_image = uploaded_image.convert("L")

            # Improve image contrast
            gray_image = ImageOps.autocontrast(gray_image)

            # Detect background brightness using image borders
            border_pixels = np.array(gray_image)
            border_values = np.concatenate([
                border_pixels[0, :],
                border_pixels[-1, :],
                border_pixels[:, 0],
                border_pixels[:, -1]
            ])

            # MNIST uses a black background
            if np.median(border_values) > 127:
                gray_image = ImageOps.invert(gray_image)

            # Find digit boundaries
            bbox = gray_image.getbbox()

            if bbox is None:
                st.warning("No digit detected in the uploaded image.")

            else:
                # Crop the digit
                gray_image = gray_image.crop(bbox)

                # Resize while maintaining proportions
                gray_image.thumbnail(
                    (20, 20),
                    Image.Resampling.LANCZOS
                )

                # Create 28x28 black background
                final_image = Image.new("L", (28, 28), 0)

                # Center the digit
                x = (28 - gray_image.width) // 2
                y = (28 - gray_image.height) // 2

                final_image.paste(gray_image, (x, y))

                # Normalize image
                image_array = np.array(
                    final_image
                ).astype("float32") / 255.0

                # Reshape for CNN
                image_array = image_array.reshape(
                    1, 28, 28, 1
                )

                # Predict digit
                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                predicted_digit = int(
                    np.argmax(predictions[0])
                )

                confidence = float(
                    np.max(predictions[0]) * 100
                )

                # Save prediction in history
                st.session_state.prediction_history.append({
                    "Prediction": predicted_digit,
                    "Confidence": f"{confidence:.2f}%",
                    "Source": "Uploaded Image"
                })

                # Display result
                
                st.markdown("### 🎯 Prediction Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.metric(
                        label="Predicted Digit",
                        value=f" {predicted_digit}"
                    )

                with result_col2:
                    st.metric(
                        label="Model Confidence",
                        value=f"{confidence:.2f}%"
                    )

                st.progress(
                    confidence / 100,
                    text=f"Confidence: {confidence:.2f}%"
                )


                st.success(
                    f"The model predicts digit {predicted_digit}!"
                )

                st.image(
                    final_image,
                    caption="Processed 28 × 28 Image",
                    width=180
                )

    # --------------------------------
    # 7. Display Prediction History
    # --------------------------------

    st.divider()

    st.markdown("### 📜 Prediction History")
    st.caption("Review the digits you have previously predicted during this session.")

    if st.session_state.prediction_history:
        st.write(f"Total Predictions: {len(st.session_state.prediction_history)}")
        st.dataframe(
            st.session_state.prediction_history,
            use_container_width=True,
            hide_index=True
        )

        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info("No predictions yet. Draw a digit to get started!")
else:
    # --------------------------------
    # 8. Model Performance Dashboard
    # --------------------------------

    st.divider()

    st.header("📊 Model Performance Dashboard")

    st.write(
        "Explore the training performance and evaluation "
        "results of our Convolutional Neural Network."
    )
    
        
    # Performance Summary
    st.markdown("### 📌 Performance Summary")

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric(
            label="Test Accuracy",
            value="99.10%"
        )

    with metric2:
        st.metric(
            label="Test Loss",
            value="0.0392"
        )

    st.divider()

    
# Training Performance Graphs
st.markdown("### 📈 Training Performance")

graph_col1, graph_col2 = st.columns(2)

with graph_col1:
    st.subheader("Accuracy")
    st.image(
        "results/accuracy_graph.png",
        caption="Training and Validation Accuracy",
        use_container_width=True
    )

with graph_col2:
    st.subheader("Loss")
    st.image(
        "results/loss_graph.png",
        caption="Training and Validation Loss",
        use_container_width=True
    )


    
# Confusion Matrix
st.divider()

st.markdown("### 🎯 Confusion Matrix")

st.write(
    "The confusion matrix shows how accurately the CNN model "
    "classifies each digit from 0 to 9. It helps identify "
    "which digits the model sometimes confuses."
)

st.image(
    "results/confusion_matrix.png",
    caption="CNN Model Confusion Matrix",
    use_container_width=True
)

