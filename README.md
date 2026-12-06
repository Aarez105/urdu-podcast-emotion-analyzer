
# Urdu Podcast Emotion Analyzer

A Streamlit application for predicting emotions in Urdu podcast transcripts.

## Features

- Upload Urdu podcast CSV files.
- Validate required columns: start_s and transcript.
- Predict four emotions: anger, happy, neutral, sad.
- Display clip-level emotion predictions.
- Visualize emotion trends in five-minute intervals.
- Display a per-clip emotion timeline.
- Download predictions as CSV.
- Cache trained models.

## Model Pipeline

Urdu transcript
-> Whitespace tokenization
-> Word2Vec embeddings (300 dimensions)
-> StandardScaler
-> EmotionMLP
-> Emotion prediction

## Model Assets

The models directory contains:

- emotion_model.pth
- scaler.pkl
- label_encoder.pkl
- urdu_word2vec.model

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run app.py

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/
3. Sign in using GitHub.
4. Select the repository.
5. Set the main file path to app.py.
6. Deploy.

## Input CSV Format

Required columns:

- start_s: Clip starting time in seconds.
- transcript: Urdu transcript of the clip.

## Emotion Classes

- anger
- happy
- neutral
- sad

## Important Notes

The model was trained using a limited dataset of two podcast episodes.
Predictions should be treated as model estimates, not definitive
assessments of a speaker's emotional state.
