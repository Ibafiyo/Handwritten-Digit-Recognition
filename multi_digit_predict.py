
from num2words import num2words
import tensorflow as tf
import numpy as np
import cv2

# Load the previously trained CNN model
model = tf.keras.models.load_model(
    "models/handwritten_digit_cnn.keras"
)

print("CNN model loaded successfully!")



# Function to predict a single digit
def predict_single_digit(image):

    # Get original dimensions
    height, width = image.shape

    # Calculate scaling while preserving aspect ratio
    scale = 20.0 / max(height, width)

    new_width = int(width * scale)
    new_height = int(height * scale)

    # Resize digit
    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    # Create a blank 28x28 image
    canvas = np.zeros((28, 28), dtype="uint8")

    # Calculate position to center the digit
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    # Place digit in the center
    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Normalize pixel values
    processed_image = canvas.astype("float32") / 255.0

    # Reshape for CNN input
    processed_image = processed_image.reshape(1, 28, 28, 1)

    # Predict digit
    predictions = model.predict(processed_image, verbose=0)

    predicted_digit = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    return predicted_digit, confidence


# Function to segment multiple digits
def segment_digits(image):

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply binary thresholding
    _, thresh = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY_INV
    )

    # Find individual digit contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    digit_images = []

    # Extract bounding boxes
    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore very small noise
        if w < 5 or h < 10:
            continue

        # Crop individual digit
        digit = thresh[y:y+h, x:x+w]

        digit_images.append((x, digit))

    # Sort digits from left to right
    digit_images.sort(key=lambda item: item[0])

    return [digit for x, digit in digit_images]


# Function to predict a complete handwritten number
def predict_multiple_digits(image):

    # Segment the image into individual digits
    digits = segment_digits(image)

    predicted_number = ""
    confidence_scores = []

    # Predict each digit separately
    for digit_image in digits:

        predicted_digit, confidence = predict_single_digit(
            digit_image
        )

        predicted_number += str(predicted_digit)
        confidence_scores.append(confidence)

    # Calculate average confidence
    if confidence_scores:
        average_confidence = np.mean(confidence_scores)
    else:
        average_confidence = 0

    return predicted_number, average_confidence


# Function to convert predicted number into English words
def number_to_words(number):

    if not number:
        return "No number detected"

    number = int(number)

    if number < 0 or number > 999999:
        return "Number out of supported range"

    words = num2words(number)

    # Capitalize the first letter
    return words.replace(",", "").replace("-", " ").title()
