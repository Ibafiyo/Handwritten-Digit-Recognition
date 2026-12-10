
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix

# Load saved CNN model
model = tf.keras.models.load_model(
    "models/handwritten_digit_cnn.keras"
)

print("Saved CNN model loaded successfully!")

# Load MNIST test dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess test images
x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Evaluate model
test_loss, test_accuracy = model.evaluate(
    x_test, y_test, verbose=1
)

print("\n----- Model Evaluation Results -----")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Generate predictions
y_pred_prob = model.predict(x_test, verbose=1)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification report
print("\n----- Classification Report -----")
print(classification_report(y_test, y_pred, digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.savefig("results/confusion_matrix.png")
plt.show()

print("\nEvaluation completed successfully!")
