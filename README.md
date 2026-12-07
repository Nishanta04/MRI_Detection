# Brain MRI Tumor Classification Using Deep Learning

<p align="center">
  <strong>A Deep Learning-Based Brain MRI Classification System Using Transfer Learning</strong>
</p>

<p align="center">
  <a href="https://mridetection.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit" alt="Live Demo">
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?style=for-the-badge&logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN-green?style=for-the-badge" alt="Deep Learning">
</p>

---

## 1. Introduction

This project focuses on developing a deep learning-based system that automatically classifies brain MRI images into four categories using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project explores and compares three pretrained architectures:

- **VGG16**
- **ResNet50**
- **InceptionV3**

VGG16 is used as the primary model for the prediction application. An interactive web application built with Streamlit allows users to upload MRI images and receive predictions with confidence scores and class-wise probabilities.

**Live Application:** https://mridetection.streamlit.app/

**GitHub Repository:** https://github.com/Nishanta04/MRI_Detection

## 2. Project Objectives

- Develop an automated brain MRI classification system.
- Classify MRI images into four categories.
- Explore transfer learning using pretrained CNN architectures.
- Compare VGG16, ResNet50, and InceptionV3.
- Apply fine-tuning to improve feature extraction.
- Evaluate performance using classification metrics.
- Visualize results using confusion matrices, ROC curves, and training graphs.
- Build an interactive application for image prediction.

## 3. Classification Categories

The model performs four-class classification.

| Class | Description |
|---|---|
| Glioma | MRI images containing a glioma tumor |
| Meningioma | MRI images containing a meningioma tumor |
| Pituitary | MRI images containing a pituitary tumor |
| No Tumor | MRI images without a detected tumor |

The model produces probabilities for all four classes and selects the class with the highest predicted probability.

## 4. Dataset

The project uses the **Brain Tumor MRI Dataset** available through Kaggle.

```text
Dataset/
│
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

The dataset is downloaded through `kagglehub` in the training notebook.

## 5. Image Preprocessing

The following preprocessing operations are applied:

- **Image resizing:** All images are resized to 128 × 128 pixels.
- **Normalization:** Pixel values are scaled from 0–255 to 0–1.
- **Data augmentation:** Random brightness and contrast adjustments are applied to training images.
- **RGB conversion:** Images are converted into RGB format for compatibility with pretrained CNN architectures.

Testing images are not augmented so that evaluation is performed on the original test data.

## 6. Deep Learning Architectures

The project explores three pretrained CNN architectures.

### VGG16

VGG16 is a convolutional neural network developed by the Visual Geometry Group at Oxford. It consists of 16 weight-bearing layers:

- 13 convolutional layers
- 3 fully connected layers

**Implementation:**

- Initialized with ImageNet pretrained weights.
- Original classification head excluded using `include_top=False`.
- Most pretrained layers are frozen.
- Last three base layers are made trainable for fine-tuning.
- A custom classification head is added for four-class classification.

**Custom Classification Head:**

```text
VGG16 Convolutional Base
          |
        Flatten
          |
    Dropout (0.3)
          |
   Dense (128, ReLU)
          |
    Dropout (0.2)
          |
   Dense (4, Softmax)
```

### ResNet50

ResNet50 is a 50-layer CNN architecture that uses residual connections. These shortcut connections help address the vanishing gradient problem and make deeper networks easier to train.

### InceptionV3

InceptionV3 uses Inception modules that perform different convolution operations in parallel. This allows the network to extract features at multiple spatial scales.

### Architecture Comparison

| Architecture | Main Concept |
|---|---|
| VGG16 | Sequential convolutional layers |
| ResNet50 | Residual connections |
| InceptionV3 | Parallel multi-scale feature extraction |

VGG16 is used as the primary model for the deployed application.

## 7. Transfer Learning and Fine-Tuning

Transfer learning uses knowledge learned by a model on a large dataset and applies it to a different task.

In this project, VGG16 uses ImageNet pretrained weights.

**Feature Extraction:** Most pretrained VGG16 layers are frozen, retaining their learned weights.

**Fine-Tuning:** The last three layers of the VGG16 base are made trainable so they can adapt their learned features to brain MRI images.

```text
ImageNet Pretrained VGG16
          |
     Frozen Layers
          |
  Trainable Last 3 Layers
          |
    Custom Classifier
          |
     Softmax Output
          |
     Four MRI Classes
```

## 8. Model Training Configuration

The primary VGG16 model uses the following configuration:

| Parameter | Value |
|---|---|
| Architecture | VGG16 |
| Input Image Size | 128 × 128 |
| Pretrained Weights | ImageNet |
| Trainable Base Layers | Last 3 layers |
| Dense Layer | 128 neurons |
| Hidden Activation | ReLU |
| Output Layer | 4 neurons |
| Output Activation | Softmax |
| Dropout | 0.3 and 0.2 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Batch Size | 20 |
| Epochs | 5 |

## 9. Model Evaluation

The model is evaluated using the testing dataset and multiple classification metrics.

- **Accuracy:** Proportion of correctly classified images.
- **Precision:** How many predicted positive samples are actually positive.
- **Recall:** How many actual positive samples are correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for each class.
- **ROC-AUC:** Measures the model's ability to distinguish between classes at different thresholds.

For four-class classification, a One-vs-Rest approach is used to calculate class-wise ROC-AUC. Macro-Average AUC summarizes performance across all four classes.

## 10. VGG16 Evaluation Results

The currently evaluated VGG16 model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 91.00% |
| Macro-Average ROC-AUC | 97.71% |
| Test Images | 1,600 |
| Epochs | 5 |

### Class-wise Observations

- **No Tumor:** Recall of 1.00.
- **Pituitary:** Recall of 0.97.
- **Glioma:** Recall of 0.72 and was frequently confused with meningioma.

*Note: These results correspond to the currently evaluated saved VGG16 model and may change if the model is retrained.*

## 11. Model Visualization

The evaluation notebook includes:

- Training and validation accuracy graphs.
- Training and validation loss graphs.
- Confusion matrix.
- Classification report.
- Class-wise ROC curves.
- AUC values for individual classes.
- Macro-average AUC.

These visualizations help analyze model learning and identify classification errors.

## 12. Interactive Web Application

An interactive web application has been developed using **Streamlit**.

The application allows users to upload a brain MRI image and obtain predictions from the trained VGG16 model.

### Website Preview

![NeuroScan Website Screenshot](assets/neuroscan-screenshot.png)

### Application Features

- MRI image upload with drag-and-drop support.
- Image preview.
- Automated image preprocessing.
- Brain tumor classification.
- Predicted class display.
- Prediction confidence score.
- Probability distribution across all four classes.
- Dark and light theme interface.

### Prediction Workflow

```text
       User Uploads MRI Image
                 |
                 v
        Image Validation
                 |
                 v
        Image Preprocessing
                 |
                 v
          VGG16 Model
                 |
                 v
        Model Prediction
                 |
                 v
       Softmax Probabilities
                 |
                 v
      Predicted Tumor Category
                 |
                 v
       Results on Streamlit UI
```

### Application Technologies

- Streamlit for application execution.
- TensorFlow/Keras for model inference.
- Pillow for image processing.
- NumPy for numerical operations.
- Hugging Face Hub for model hosting.
- HTML, CSS, and JavaScript for the frontend interface.

## 13. Model Hosting and Deployment

The trained VGG16 model is hosted separately on Hugging Face to avoid storing the large model file directly in the GitHub repository.

**Hugging Face Model Repository:**

https://huggingface.co/Nishanta04/brain-tumor-model

The Streamlit application downloads the trained model using `huggingface_hub`.

```python
HF_REPO_ID = "Nishanta04/brain-tumor-model"
HF_MODEL_FILENAME = "model.keras"
```

The application supports loading the model from Hugging Face or from a locally configured model path.

## 14. Repository Structure

```text
MRI_Detection/
│
├── .devcontainer/
│
├── .streamlit/
│
├── assets/
│   └── neuroscan-screenshot.png
│
├── VGG16_model/
│   ├── model.keras
│   └── metrics.csv
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── InceptionV3.ipynb
├── ResNet50.ipynb
├── VGG16.ipynb
│
├── app.py
├── streamlit_app.py
├── download_model.py
├── requirements.txt
├── .gitignore
├── .python-version
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `VGG16.ipynb` | Main VGG16 training and evaluation notebook |
| `ResNet50.ipynb` | ResNet50 experimental notebook |
| `InceptionV3.ipynb` | InceptionV3 experimental notebook |
| `streamlit_app.py` | Main Streamlit application and inference logic |
| `app.py` | Earlier Flask application implementation |
| `frontend/` | HTML, CSS, and JavaScript frontend |
| `VGG16_model/` | Local model artifacts and training metrics |
| `download_model.py` | Downloads the trained model from Hugging Face |
| `requirements.txt` | Python dependencies |

## 15. Installation and Setup

### Prerequisites

- Python version supported by the installed TensorFlow release.
- Git.
- pip.
- Internet connection for downloading the pretrained model.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Nishanta04/MRI_Detection.git
```

### Step 2: Navigate to the Project

```bash
cd MRI_Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Linux/macOS:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will be available at:

```text
http://localhost:8501
```

The application downloads the trained model from Hugging Face automatically when needed.

## 16. Training the Model

To reproduce the training process:

1. Clone the repository.
2. Install the notebook dependencies, including `kagglehub` and `seaborn`.
3. Open `VGG16.ipynb` in Jupyter Notebook or VS Code.
4. Run the notebook cells sequentially.
5. Allow the dataset and pretrained weights to download.
6. Execute the preprocessing and model training steps.
7. Evaluate the trained model using the testing dataset.

The trained model and metrics are saved under the `VGG16_model/` directory.

The class order used during training must be preserved when configuring the deployed application.

## 17. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| NumPy | Numerical computation |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model evaluation metrics |
| Pillow | Image processing |
| Jupyter Notebook | Experimentation and training |
| Streamlit | Interactive web application |
| Hugging Face Hub | Model hosting |

## 18. Future Improvements

- Experimenting with additional architectures such as EfficientNet and DenseNet.
- Hyperparameter optimization.
- Improving performance on classes with lower recall.
- Adding Grad-CAM visualizations for model interpretability.
- Introducing more extensive data augmentation.
- Evaluating the model on external MRI datasets.
- Optimizing model inference time.
- Exploring model quantization and lightweight deployment.

## 19. Limitations

- Model performance depends on the quality and distribution of the training dataset.
- The model may not generalize equally well to MRI scans from different hospitals or imaging systems.
- Some tumor categories may be more difficult to distinguish than others.
- Predictions are based on learned image patterns and do not provide clinical reasoning.
- Further validation on independent datasets is required before any clinical application could be considered.

## 20. Medical Disclaimer

**This project is developed strictly for educational and research purposes.**

The model is not a clinically validated medical diagnostic system and must not be used to diagnose brain tumors, make treatment decisions, or replace professional medical advice.

Always consult qualified healthcare professionals for medical diagnosis and treatment.

## 21. Acknowledgements

- Kaggle for providing access to the Brain Tumor MRI Dataset.
- TensorFlow and Keras for deep learning tools and pretrained architectures.
- The developers of VGG16, ResNet50, and InceptionV3.
- Hugging Face for model hosting.
- Streamlit for application development and deployment.

## 22. Author

**Nishanta Makkar**

M.E. Artificial Intelligence  
Thapar Institute of Engineering and Technology, Patiala

- GitHub: https://github.com/Nishanta04
- Project: https://github.com/Nishanta04/MRI_Detection

---

<p align="center">
  <strong>Brain MRI Tumor Classification Using Deep Learning</strong><br>
  Built with Python, TensorFlow, Keras and Streamlit.
</p>
