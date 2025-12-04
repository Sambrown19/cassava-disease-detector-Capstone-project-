# 🌿 Cassava Leaf Disease Detection System

An AI-powered web application for detecting diseases in cassava leaves using deep learning.

## 📋 Features

- **5 Disease Classes:** CBB, CBSD, CGM, CMD, and Healthy
- **Deep Learning Model:** MobileNetV2 with Transfer Learning
- **Web Interface:** User-friendly Streamlit application
- **Real-time Predictions:** Upload images and get instant results

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/cassava-disease-detector.git
cd cassava-disease-detector
```

2. Install dependencies:
```bash
pip install tensorflow tensorflow-datasets streamlit numpy pillow plotly matplotlib
```

## 📊 Dataset

This project uses the Cassava Leaf Disease dataset from TensorFlow Datasets (9,430 images).

## 🎯 Usage

### Download Dataset
```bash
python download_tfds_dataset.py
```

### Train Model
```bash
python train_tfds_model.py
```

### Run Application
```bash
streamlit run app_production.py
```

Or run the demo version:
```bash
streamlit run app.py
```

## 📁 Project Structure
```
cassava-disease-detector/
├── app.py                      # Demo application
├── app_production.py           # Production app with trained model
├── download_tfds_dataset.py    # Dataset downloader
├── train_tfds_model.py         # Model training script
├── fix_model.py               # Model compatibility fixer
└── README.md                   # This file
```

## 🎓 Model Details

- **Architecture:** MobileNetV2 (Transfer Learning)
- **Input Size:** 224x224 pixels
- **Training Data:** 5,656 images
- **Validation Data:** 1,889 images
- **Classes:** 5 disease types

## 🌍 About Cassava Diseases

Cassava is a crucial crop in Africa. This system helps farmers detect:
- **CBB:** Cassava Bacterial Blight
- **CBSD:** Cassava Brown Streak Disease
- **CGM:** Cassava Green Mottle
- **CMD:** Cassava Mosaic Disease

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset from TensorFlow Datasets
- Original data collected by Makerere AI Lab, Uganda