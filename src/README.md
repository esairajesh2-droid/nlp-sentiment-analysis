# 🎬 Movie Sentiment Analysis using NLP and Machine Learning

An end-to-end Natural Language Processing (NLP) and Machine Learning project that analyzes movie reviews and classifies them into **Positive** and **Negative** sentiments.

This project combines text preprocessing, TF-IDF feature extraction, and a Linear Support Vector Classification (LinearSVC) model to identify the sentiment expressed in movie reviews.

The application provides an interactive interface built using Streamlit, allowing users to analyze movie reviews through both text input and voice input.

---

## 🚀 Project Overview

Movie reviews contain valuable information about viewers' opinions, experiences, and emotions.

The objective of this project is to develop a Machine Learning-based sentiment analysis system that automatically identifies whether a movie review expresses a positive or negative opinion.

The application accepts user input in two ways:

- **Text Input:** Users can directly enter their movie reviews.
- **Voice Input:** Users can record their reviews, which are converted into text using speech recognition.

After receiving the input, the application performs text preprocessing, transforms the text using a trained TF-IDF vectorizer, and passes the resulting features to the trained LinearSVC model for sentiment prediction.

---

## ✨ Key Features

- **Text Preprocessing:** Lowercase conversion, punctuation removal, stopword removal, and stemming.
- **Tokenization:** Splitting sentences into individual words.
- **Stopword Removal:** Removing unnecessary words while preserving important negation words such as `not`, `no`, `nor`, and `never`.
- **Stemming:** Reducing words to their root forms using Porter Stemmer.
- **TF-IDF Vectorization:** Converting textual data into numerical feature representations.
- **Machine Learning Classification:** Using LinearSVC for sentiment classification.
- **Model Serialization:** Saving and loading trained ML models using Joblib.
- **Text-Based Prediction:** Predicting sentiment from manually entered movie reviews.
- **Voice-Based Prediction:** Recording movie reviews and converting speech into text using SpeechRecognition.
- **Interactive Web Application:** Providing an intuitive user interface using Streamlit.

---

## 🧠 NLP Workflow

The project follows a complete NLP pipeline:

1. Dataset Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Text Preprocessing
5. Lowercase Conversion
6. Punctuation Removal
7. Tokenization
8. Stopword Removal
9. Stemming using Porter Stemmer
10. Feature Extraction using TF-IDF
11. Machine Learning Model Training
12. Model Evaluation
13. Model Saving using Joblib
14. Sentiment Prediction

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| NLP | NLTK |
| Text Preprocessing | Regular Expressions, Porter Stemmer |
| Feature Extraction | TF-IDF |
| Machine Learning | Scikit-learn |
| Classification Algorithm | LinearSVC |
| Model Serialization | Joblib |
| Web Framework | Streamlit |
| Voice Recognition | SpeechRecognition |
| Audio Recording | Audio Recorder Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

---

## 📂 Project Structure

```text
nlp-sentiment-analysis/
│
├── artifacts/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── data/
│
├── notebooks/
│
├── src/
│
├── .devcontainer/
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/esairajesh2-droid/nlp-sentiment-analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd nlp-sentiment-analysis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Execute the following command from the project root directory:

```bash
streamlit run app.py
```

After executing the command, Streamlit will start the application and provide a local URL.

Open that URL in your browser to access the Movie Sentiment Analyzer.

---

## 💻 Application Usage

### ✍️ Text-Based Sentiment Analysis

1. Open the Movie Sentiment Analyzer application.
2. Navigate to the text input section.
3. Enter your movie review.
4. Click the **Analyze Sentiment** button.
5. View the predicted sentiment.

### 🎤 Voice-Based Sentiment Analysis

1. Navigate to the Speak Your Movie Review section.
2. Click the microphone button.
3. Record your movie review.
4. Click the **Analyze Voice Review** button.
5. The application converts your speech into text.
6. The recognized text is passed to the sentiment prediction pipeline.
7. View the predicted sentiment.

**Note:** Voice recognition uses Google's speech recognition service and requires an active internet connection.

---

## 🔍 Model Prediction Workflow

The application follows the following prediction architecture:

```text
              User Input
                  |
          -----------------
          |               |
      Text Input      Voice Input
          |               |
          |        Speech Recognition
          |               |
          |          Recognized Text
          |               |
          -----------------
                  |
                  v
          Text Preprocessing
                  |
                  v
          TF-IDF Vectorization
                  |
                  v
             LinearSVC
                  |
                  v
          Sentiment Prediction
                  |
          -----------------
          |               |
       Positive        Negative
```

---

## 💾 Model Artifacts

The project uses two serialized artifacts stored inside the `artifacts/` directory.

| File | Description |
|---|---|
| `sentiment_model.pkl` | Stores the trained LinearSVC sentiment classification model. |
| `tfidf_vectorizer.pkl` | Stores the fitted TF-IDF vectorizer used to transform input text into numerical features. |

Both artifacts are loaded using Joblib when the Streamlit application starts.

The same preprocessing and vectorization workflow is applied to new user inputs before generating predictions.

---

## 👨‍💻 About the Developer

### Sai Rajesh

**Python Developer | Machine Learning & NLP Enthusiast**

I independently designed and developed this end-to-end Movie Sentiment Analysis project, implementing the complete workflow from text preprocessing and feature engineering to Machine Learning model integration and application development.

This project demonstrates my practical implementation of Natural Language Processing and Machine Learning techniques to solve a real-world text classification problem.

### Project Development & Implementation

I worked on the following components of this project:

- Designed and implemented the NLP preprocessing pipeline.
- Performed text cleaning, tokenization, stopword removal, and stemming.
- Implemented TF-IDF for numerical text representation.
- Developed and integrated a LinearSVC classification model.
- Implemented model serialization and loading using Joblib.
- Built an interactive Streamlit web application.
- Integrated voice recording and speech recognition.
- Connected the NLP prediction pipeline with both text and voice inputs.
- Organized the project into reusable components and directories.

### Connect With Me

🐙 **GitHub Profile:**  
https://github.com/esairajesh2-droid

📂 **Project Repository:**  
https://github.com/esairajesh2-droid/nlp-sentiment-analysis

---

## ⭐ Support

If you find this project interesting, feel free to explore the repository, share your feedback, and give it a star!

---

**Developed with dedication by Sai Rajesh.**

*Turning Natural Language Processing concepts into practical Machine Learning applications.*
