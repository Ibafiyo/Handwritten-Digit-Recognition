
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Step 1: Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Step 2: Reshape images for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Display processed dataset information
print("Training images shape:", x_train.shape)
print("Testing images shape:", x_test.shape)

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("First image label:", y_train[0])

# Display a processed image
plt.imshow(x_train[0].squeeze(), cmap="gray")
plt.title(f"Digit: {y_train[0]}")
plt.axis("off")
plt.show()


# Step 3: Build CNN model

model = tf.keras.models.Sequential([

    # Input layer
    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First convolutional layer
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    # First pooling layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolutional layer
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),

    # Second pooling layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convert feature maps into a 1D vector
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Output layer: 10 digits (0 to 9)
    tf.keras.layers.Dense(10, activation="softmax")
])

# Display model architecture
model.summary()


# Step 4: Compile the CNN model

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN model compiled successfully!")


# Step 5: Train the CNN model

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

print("\nModel training completed successfully!")


# Step 6: Save the trained CNN model

model.save("models/handwritten_digit_cnn.keras")

print("\nModel saved successfully!")

# Step 6: Evaluate the model on test dataset

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

print("\n----- Model Evaluation Results -----")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Generate predictions
y_pred_prob = model.predict(x_test)

# Convert probabilities into predicted digits
y_pred = np.argmax(y_pred_prob, axis=1)

print("\nPredictions generated successfully!")

# Step 7: Generate classification report

from sklearn.metrics import classification_report

print("\n----- Classification Report -----")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)

# Step 8: Generate confusion matrix

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.savefig("results/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")

# Step 9: Plot training and validation accuracy

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("results/accuracy_graph.png")
plt.show()


# Step 10: Plot training and validation loss

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("results/loss_graph.png")
plt.show()

print("\nAccuracy and loss graphs saved successfully!")
