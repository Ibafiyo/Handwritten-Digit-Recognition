import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained CNN model
model = tf.keras.models.load_model(
    "models/handwritten_digit_cnn.keras"
)

print("CNN model loaded successfully!")

# Load MNIST test dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Select one test image
index = 17

image = x_test[index]
actual_digit = y_test[index]

# Preprocess image
processed_image = image.astype("float32") / 255.0
processed_image = processed_image.reshape(1, 28, 28, 1)

# Predict digit
predictions = model.predict(processed_image, verbose=0)

predicted_digit = np.argmax(predictions[0])
confidence = np.max(predictions[0]) * 100

# Display results
print("\n----- Prediction Results -----")
print("Actual Digit:", actual_digit)
print("Predicted Digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")

# Display original image
plt.imshow(image, cmap="gray")
plt.title(f"Predicted: {predicted_digit} | Actual: {actual_digit}")
plt.axis("off")
plt.show()
