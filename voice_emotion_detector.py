import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = r"C:\AIprojects\audio_speech_actors_01-24"

emotions = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def extract_features(file_path):
    data, sample_rate = librosa.load(file_path, duration=2.5, offset=0.6)
    mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate, n_mfcc=40).T, axis=0)
    return mfccs

features = []
for dirpath, dirnames, filenames in os.walk(DATA_PATH):
    for file in filenames:
        if file.endswith(".wav"):
            emotion_code = file.split("-")[2]
            emotion = emotions.get(emotion_code)
            if emotion is not None:
                path = os.path.join(dirpath, file)
                mfccs = extract_features(path)
                features.append([mfccs, emotion])

df = pd.DataFrame(features, columns=['features', 'emotion'])
print("Data loaded successfully!")
print(df.head())

X = np.array(df['features'].tolist())
y = np.array(df['emotion'].tolist())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Model trained successfully!")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Emotion Detection Confusion Matrix')
plt.show()
