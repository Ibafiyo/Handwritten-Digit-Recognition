# Handwritten Digit Recognition System Using CNN

A deep learning-based application that recognizes handwritten digits and multi-digit numbers using a Convolutional Neural Network (CNN).

## 📌 Project Overview

The Handwritten Digit Recognition System uses a CNN model trained on the MNIST dataset to recognize handwritten digits from 0 to 9.

The application also supports multi-digit number recognition, converts predicted numbers into English words, and provides an interactive interface built using Streamlit.

## ✨ Features

- Single-digit recognition (0–9).
- Multi-digit number recognition.
- Conversion of numbers into English words.
- Interactive drawing canvas.
- Image upload and prediction.
- Prediction confidence display.
- Prediction history.
- Model performance dashboard.
- Accuracy and loss graphs.
- Confusion matrix visualization.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | CNN model development |
| NumPy | Numerical operations |
| OpenCV | Image processing and digit segmentation |
| Pillow | Image preprocessing |
| Streamlit | Web application interface |
| Matplotlib | Performance visualization |
| Scikit-learn | Model evaluation |
| Num2words | Number-to-words conversion |

## 🧠 Model Performance

The trained CNN model achieved the following results on the MNIST test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 99.10% |
| Test Loss | 0.0392 |

The project includes accuracy graphs, loss graphs, and a confusion matrix for model evaluation.

## 📂 Project Structure

```text
Handwritten-Digit-Recognition/
│
├── app.py
├── train.py
├── evaluate.py
├── predict.py
├── multi_digit_predict.py
├── requirements.txt
├── README.md
│
├── models/
│   └── handwritten_digit_cnn.keras
│
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   └── confusion_matrix.png
│
├── dataset/
├── notebooks/
└── .github/
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ibafiyo/Handwritten-Digit-Recognition.git
```

### 2. Open the Project Folder

```bash
cd Handwritten-Digit-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 🚀 How to Use

1. Open the application.
2. Select the Digit Recognition page.
3. Draw a digit or multi-digit number on the canvas, or upload a handwritten digit image.
4. Click the recognition button.
5. View the predicted result and confidence.
6. For drawn numbers, view the number converted into English words.
7. Visit the Model Performance page to explore evaluation graphs.

## ⚠️ Limitations

- Multi-digit recognition works best when digits are clearly separated.
- Touching or overlapping handwritten digits may affect segmentation accuracy.
- Recognition performance depends on handwriting style and image quality.
- Uploaded images currently support single-digit prediction.

## 🔮 Future Enhancements

- Improve recognition of touching and overlapping digits.
- Support multi-digit recognition from uploaded images.
- Train the model with more diverse handwriting styles.
- Add support for handwritten mathematical expressions.

## 👨‍💻 Author

**Mohd Ibad**

B.Tech, Computer Science and Engineering  
University of Lucknow

## 🔗 GitHub Repository

[Handwritten Digit Recognition System](https://github.com/Ibafiyo/Handwritten-Digit-Recognition)
