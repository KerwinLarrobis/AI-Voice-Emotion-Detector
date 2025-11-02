AI Voice Emotion Detector

A Python project that classifies emotions from speech using the RAVDESS dataset and a Random Forest model.

Setup

1. Download the RAVDESS dataset (https://zenodo.org/record/1188976) and extract it locally.
2. Update the DATA_PATH variable in emotion_detector.py with the path to the extracted dataset.
3. Install required packages:
   pip install numpy pandas librosa scikit-learn matplotlib seaborn

Usage

Run the script:
   python emotion_detector.py

The script will load the data, train the model, evaluate its performance, and display a confusion matrix.
