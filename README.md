# Handwritten Digit Recognition System Using CNN

## 1. Project Overview

The Handwritten Digit Recognition System is a deep learning-based application that recognizes handwritten digits from 0 to 9 using a Convolutional Neural Network (CNN).

The system allows users to draw digits directly on an interactive canvas or upload an image containing a handwritten digit. The trained CNN model processes the input and predicts the corresponding digit along with its confidence score.

## 2. Objectives

- Develop a CNN model for handwritten digit classification.
- Train and evaluate the model using the MNIST dataset.
- Build an interactive web application using Streamlit.
- Allow users to draw and upload handwritten digits.
- Display prediction results and confidence scores.
- Visualize model performance through graphs and a confusion matrix.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning and CNN |
| NumPy | Numerical operations |
| Matplotlib | Graph visualization |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Pillow | Image processing |

## 4. Dataset

The project uses the MNIST handwritten digit dataset.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Classes: 10 (digits 0–9)

## 5. CNN Model

The model consists of:

1. Input Layer
2. Convolutional Layer (32 filters)
3. Max Pooling Layer
4. Convolutional Layer (64 filters)
5. Max Pooling Layer
6. Flatten Layer
7. Dense Layer (128 neurons)
8. Output Layer (10 neurons with Softmax)

## 6. Application Features

- Interactive digit drawing canvas.
- Handwritten digit image upload.
- Digit prediction with confidence score.
- Probability distribution chart.
- Prediction history.
- Clear history functionality.
- Model performance dashboard.
- Accuracy and loss graphs.
- Confusion matrix.
- Light and dark theme compatibility.

## 7. Model Evaluation

The trained model achieved the following results on the MNIST test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 99.10% |
| Test Loss | 0.0392 |

## 8. Project Structure

```text
Handwritten-Digit-Recognition/
│
├── app/
├── dataset/
├── models/
│   └── handwritten_digit_cnn.keras
├── notebooks/
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   └── confusion_matrix.png
│
├── app.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

## 9. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Navigate to the project folder**

```bash
cd Handwritten-Digit-Recognition
```

**Step 3: Create a virtual environment**

```bash
python -m venv venv
```

**Step 4: Activate the virtual environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Run the application**

```bash
streamlit run app.py
```

## 10. Future Enhancements

- Improve recognition of different handwriting styles.
- Add support for recognizing multiple digits.
- Improve image preprocessing for uploaded images.
- Add more detailed model evaluation features.

## 11. Conclusion

The project demonstrates how Convolutional Neural Networks can be used for handwritten digit recognition. It combines deep learning, image processing, and an interactive web interface to provide an easy-to-use digit recognition system.