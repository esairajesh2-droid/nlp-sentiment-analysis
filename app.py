
import streamlit as st
import joblib
import re
import nltk
import speech_recognition as sr
import io
import wave

from audio_recorder_streamlit import audio_recorder

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}

.block-container {
    padding-top: 3rem;
    max-width: 850px;
}

.stApp,
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #f8fafc !important;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #cbd5e1;
    margin-bottom: 40px;
}

.stTextArea textarea {
    background-color: #1e293b !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
}

.stButton button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-size: 17px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    border: none;
    transform: scale(1.02);
}

.result-card {
    padding: 30px;
    border-radius: 16px;
    text-align: center;
    margin-top: 30px;
}

.result-card h2 {
    font-size: 28px;
    margin-bottom: 10px;
}

.result-card p {
    font-size: 16px;
    margin: 0;
}

.positive {
    background-color: #064e3b;
    border: 1px solid #10b981;
}

.negative {
    background-color: #7f1d1d;
    border: 1px solid #ef4444;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_models():

    nltk.download("stopwords", quiet=True)

    model = joblib.load(
        "artifacts/sentiment_model.pkl"
    )

    vectorizer = joblib.load(
        "artifacts/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_models()


# ---------------- TEXT PREPROCESSING ----------------

stop_words = set(stopwords.words("english"))

stop_words = stop_words - {
    "not", "no", "nor", "never"
}

ps = PorterStemmer()


def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    words = [
        ps.stem(word) for word in words
    ]

    return ' '.join(words)


# ---------------- SENTIMENT PREDICTION ----------------

def predict_sentiment(review):

    cleaned_review = preprocess_text(review)

    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    prediction = model.predict(
        review_vector
    )[0]

    return str(prediction).lower()


# ---------------- DISPLAY RESULT ----------------

def display_result(sentiment):

    if sentiment == "positive":

        st.markdown("""
        <div class="result-card positive">
            <h2>😊 Positive Sentiment</h2>
            <p>This review expresses a positive opinion!</p>
        </div>
        """, unsafe_allow_html=True)

    elif sentiment == "negative":

        st.markdown("""
        <div class="result-card negative">
            <h2>😞 Negative Sentiment</h2>
            <p>This review expresses a negative opinion.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.info(f"Predicted Sentiment: {sentiment}")


# ---------------- APPLICATION HEADER ----------------

st.markdown(
    '<div class="title">🎬 Movie Sentiment Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand the emotions behind your movie reviews using Machine Learning.'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- TEXT INPUT ----------------

st.subheader("✍️ Enter Your Movie Review")

review = st.text_area(
    "Movie Review",
    placeholder="Write your movie experience here...",
    height=180,
    label_visibility="collapsed"
)


if st.button("✨ Analyze Sentiment", use_container_width=True):

    if not review.strip():

        st.warning("Please enter a movie review first.")

    else:

        sentiment = predict_sentiment(review)

        display_result(sentiment)


# ---------------- VOICE INPUT ----------------

st.divider()

st.subheader("🎤 Speak Your Movie Review")

st.write("Click the microphone button and record your movie review.")

audio_bytes = audio_recorder(
    text="",
    recording_color="#e74c3c",
    neutral_color="#6366f1",
    icon_name="microphone",
    icon_size="2x"
)


if audio_bytes:

    st.audio(audio_bytes, format="audio/wav")

    if st.button("🎯 Analyze Voice Review", use_container_width=True):

        recognizer = sr.Recognizer()

        try:

            with sr.AudioFile(io.BytesIO(audio_bytes)) as source:

                audio = recognizer.record(source)

            voice_review = recognizer.recognize_google(audio)

            st.success("Speech recognized successfully!")

            st.write("**Recognized Review:**")

            st.write(voice_review)

            sentiment = predict_sentiment(voice_review)

            display_result(sentiment)

        except sr.UnknownValueError:

            st.warning("Could not understand your voice. Please try again.")

        except sr.RequestError:

            st.error("Speech recognition service unavailable. Check your internet connection.")

        except Exception as e:

            st.error(f"Audio processing error: {e}")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Built with Python | Streamlit | Scikit-learn | TF-IDF | LinearSVC | Speech Recognition
</div>
""", unsafe_allow_html=True)
