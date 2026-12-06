
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import os

from gensim.models import KeyedVectors

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Urdu Podcast Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Urdu Podcast Emotion Analyzer")

st.write(
    "Upload a CSV containing Urdu podcast transcripts "
    "to analyze emotions clip by clip."
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# --------------------------------------------------
# MODEL ARCHITECTURE
# --------------------------------------------------

class EmotionMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(300, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------------------------
# LOAD MODELS ONCE
# --------------------------------------------------

@st.cache_resource
def load_models():

    model = EmotionMLP()

    checkpoint = torch.load(
        os.path.join(MODEL_DIR, "emotion_model.pth"),
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = joblib.load(
        os.path.join(MODEL_DIR, "scaler.pkl")
    )

    label_encoder = joblib.load(
        os.path.join(MODEL_DIR, "label_encoder.pkl")
    )

    word2vec = KeyedVectors.load(
        os.path.join(MODEL_DIR, "urdu_word_vectors.kv")
    )

    return model, scaler, label_encoder, word2vec


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def generate_embedding(text, word2vec):

    tokens = str(text).split()

    vectors = [
        word2vec[token]
        for token in tokens
        if token in word2vec
    ]

    if len(vectors) == 0:
        return np.zeros(300, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload podcast transcript CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    required_columns = ["start_s", "transcript"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )
        st.stop()

    if df.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

    if df["transcript"].isna().all():
        st.error("No transcripts found in the CSV.")
        st.stop()

    st.success(f"CSV loaded successfully: {len(df)} clips")

    st.subheader("Uploaded data preview")
    st.dataframe(df.head(10), use_container_width=True)

    if st.button("Analyze Podcast Emotions", type="primary"):

        try:
            model, scaler, label_encoder, word2vec = load_models()

            progress_bar = st.progress(0)
            status_text = st.empty()

            embeddings = []

            total = len(df)

            for i, transcript in enumerate(df["transcript"]):

                embedding = generate_embedding(
                    transcript if pd.notna(transcript) else "",
                    word2vec
                )

                embeddings.append(embedding)

                progress_bar.progress(
                    int(((i + 1) / total) * 50)
                )

                status_text.write(
                    f"Processing Urdu transcripts: {i+1}/{total}"
                )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32
            )

            scaled_embeddings = scaler.transform(embeddings)

            inputs = torch.tensor(
                scaled_embeddings,
                dtype=torch.float32
            )

            with torch.no_grad():
                logits = model(inputs)
                probabilities = torch.softmax(logits, dim=1)

            predicted_indices = torch.argmax(
                probabilities,
                dim=1
            ).numpy()

            predicted_labels = label_encoder.inverse_transform(
                predicted_indices
            )

            confidence = probabilities.max(dim=1).values.numpy()

            progress_bar.progress(100)
            status_text.success("Emotion analysis completed!")

            # Add predictions to uploaded dataframe
            result_df = df.copy()

            result_df["predicted_emotion"] = predicted_labels
            result_df["confidence"] = confidence

            st.session_state["emotion_results"] = result_df

        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.exception(e)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "emotion_results" in st.session_state:

    result_df = st.session_state["emotion_results"]

    st.subheader("Emotion prediction results")

    st.dataframe(
        result_df,
        use_container_width=True
    )

    csv_data = result_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Download predictions as CSV",
        data=csv_data,
        file_name="urdu_emotion_predictions.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# EMOTION TREND: FIVE-MINUTE BINS
# --------------------------------------------------

    st.divider()
    st.subheader("Emotion trends over podcast")

    result_df["start_s"] = pd.to_numeric(
        result_df["start_s"],
        errors="coerce"
    )

    trend_df = result_df.dropna(
        subset=["start_s"]
    ).copy()

    if not trend_df.empty:

        trend_df["time_bin"] = (
            (trend_df["start_s"] // 300) * 300
        )

        trend_df["time_bin_minutes"] = (
            trend_df["time_bin"] / 60
        )

        trend_counts = pd.crosstab(
            trend_df["time_bin_minutes"],
            trend_df["predicted_emotion"],
            normalize="index"
        ) * 100

        emotion_order = ["anger", "happy", "neutral", "sad"]

        trend_counts = trend_counts.reindex(
            columns=emotion_order,
            fill_value=0
        )

        st.caption(
            "Percentage share of predicted emotions in each five-minute interval."
        )

        st.line_chart(
            trend_counts,
            use_container_width=True
        )

        st.subheader("Per-clip emotion timeline")

        timeline_df = trend_df[
            ["start_s", "predicted_emotion", "confidence"]
        ].sort_values("start_s")

        emotion_positions = {
            "anger": 0,
            "happy": 1,
            "neutral": 2,
            "sad": 3
        }

        timeline_df["emotion_position"] = (
            timeline_df["predicted_emotion"].map(emotion_positions)
        )

        st.caption(
            "Each point represents one podcast clip and its predicted emotion."
        )

        st.scatter_chart(
            timeline_df,
            x="start_s",
            y="emotion_position",
            color="predicted_emotion",
            use_container_width=True
        )

        st.write(
            "Emotion axis: 0 = anger, 1 = happy, "
            "2 = neutral, 3 = sad"
        )

    else:
        st.warning(
            "No valid numeric timestamps were found for visualization."
        )
