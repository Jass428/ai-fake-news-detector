
import streamlit as st
import joblib
import re
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from datetime import datetime

# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🤖",
    layout="wide"
)

MODEL_FILE = "models/fake_news_model.pkl"

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_FILE)
    except FileNotFoundError:
        return None

model = load_model()

# ---------------- CLEAN TEXT ----------------

def clean_text(text):
    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        " ",
        text
    )

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ---------------- TEXT STATISTICS ----------------

def get_text_statistics(text):

    words = text.split()

    sentences = re.split(r"[.!?]+", text)

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return {
        "Characters": len(text),
        "Words": len(words),
        "Sentences": len(sentences),
        "Unique Words": len(set(words))
    }

# ---------------- AI PREDICTION ----------------

def predict_news(text):

    cleaned_text = clean_text(text)

    prediction = model.predict([cleaned_text])[0]

    probabilities = model.predict_proba([cleaned_text])[0]

    classes = list(model.classes_)

    fake_index = classes.index(0)
    real_index = classes.index(1)

    fake_probability = probabilities[fake_index] * 100
    real_probability = probabilities[real_index] * 100

    if prediction == 0:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    confidence = max(fake_probability, real_probability)

    return {
        "result": result,
        "confidence": confidence,
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "cleaned_text": cleaned_text
    }

# ---------------- WORD ANALYSIS ----------------

def get_word_analysis(text):

    words = clean_text(text).split()

    word_counts = Counter(words)

    common_words = word_counts.most_common(10)

    return common_words

# ---------------- MODEL FEATURE ANALYSIS ----------------

def get_model_features(text):

    try:

        tfidf = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]

        cleaned_text = clean_text(text)

        vector = tfidf.transform([cleaned_text])

        feature_names = tfidf.get_feature_names_out()

        coefficients = classifier.coef_[0]

        active_indices = vector.nonzero()[1]

        features = []

        for index in active_indices:

            word = feature_names[index]

            score = coefficients[index]

            features.append({
                "Word / Phrase": word,
                "Model Weight": score
            })

        feature_df = pd.DataFrame(features)

        if not feature_df.empty:

            feature_df["Absolute Weight"] = (
                feature_df["Model Weight"].abs()
            )

            feature_df = feature_df.sort_values(
                "Absolute Weight",
                ascending=False
            )

        return feature_df.head(10)

    except Exception:

        return pd.DataFrame()

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:

    st.session_state.history = []

# ---------------- SIDEBAR ----------------

st.sidebar.title("🤖 AI News Analyzer")

page = st.sidebar.radio(
    "Choose Section",
    [
        "News Analyzer",
        "Dashboard",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Machine Learning Model: Logistic Regression"
)

st.sidebar.caption(
    "Text Processing: TF-IDF"
)

# ---------------- HEADER ----------------

st.title("🤖 AI Fake News Detection System")

st.markdown(
    """
    Analyze news articles using Natural Language Processing
    and Machine Learning.
    """
)

st.warning(
    "Educational project: predictions are model estimates, "
    "not proof that an article is true or false. "
    "Always verify news using reliable sources."
)

# ---------------- MODEL CHECK ----------------

if model is None:

    st.error(
        "Model not found. Please run train.py first."
    )

    st.stop()

# ---------------- NEWS ANALYZER ----------------

if page == "News Analyzer":

    st.subheader("📰 Enter News Article")

    news_text = st.text_area(
        "Paste the news article here:",
        height=250,
        placeholder="Enter the news headline and article content..."
    )

    analyze_button = st.button(
        "🔍 Analyze News",
        type="primary"
    )

    if analyze_button:

        if not news_text.strip():

            st.warning("Please enter some news text.")

        else:

            result = predict_news(news_text)

            st.session_state.last_result = result
            st.session_state.last_text = news_text

            st.session_state.history.append({

                "Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

                "Prediction": result["result"],

                "Confidence": round(
                    result["confidence"], 2
                ),

                "Words": len(news_text.split())

            })

    # Show most recent result

    if "last_result" in st.session_state:

        result = st.session_state.last_result

        st.markdown("---")

        st.subheader("📊 AI Analysis Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Prediction",
            result["result"]
        )

        col2.metric(
            "Model Confidence",
            f"{result['confidence']:.2f}%"
        )

        col3.metric(
            "Article Words",
            len(st.session_state.last_text.split())
        )

        if result["result"] == "FAKE NEWS":

            st.error(
                "The model classified this article as FAKE."
            )

        else:

            st.success(
                "The model classified this article as REAL."
            )

        # Probability chart

        st.subheader("📈 Prediction Probability")

        probability_df = pd.DataFrame({

            "Category": ["Fake News", "Real News"],

            "Probability": [
                result["fake_probability"],
                result["real_probability"]
            ]

        })

        st.bar_chart(
            probability_df.set_index("Category")
        )

        st.progress(
            int(result["fake_probability"]),
            text="Fake News Probability"
        )

        st.progress(
            int(result["real_probability"]),
            text="Real News Probability"
        )

        # Statistics

        st.subheader("📝 Article Statistics")

        statistics = get_text_statistics(
            st.session_state.last_text
        )

        stats_cols = st.columns(4)

        for col, (name, value) in zip(
            stats_cols,
            statistics.items()
        ):

            col.metric(name, value)

        # Word analysis

        st.subheader("🔤 Most Common Words")

        common_words = get_word_analysis(
            st.session_state.last_text
        )

        if common_words:

            word_df = pd.DataFrame(
                common_words,
                columns=["Word", "Frequency"]
            )

            st.dataframe(
                word_df,
                use_container_width=True
            )

        # Model explanation

        st.subheader("🧠 Model Feature Analysis")

        st.caption(
            "These are influential words or phrases in the "
            "trained model. They are not proof of misinformation."
        )

        feature_df = get_model_features(
            st.session_state.last_text
        )

        if not feature_df.empty:

            st.dataframe(
                feature_df[
                    ["Word / Phrase", "Model Weight"]
                ],
                use_container_width=True
            )

        else:

            st.info(
                "Feature analysis is unavailable for this article."
            )

        # Download report

        report = f"""
AI FAKE NEWS DETECTION REPORT
-----------------------------

Date:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Prediction:
{result["result"]}

Model Confidence:
{result["confidence"]:.2f}%

Fake News Probability:
{result["fake_probability"]:.2f}%

Real News Probability:
{result["real_probability"]:.2f}%

Article Statistics:
{statistics}

Original Article:
{st.session_state.last_text}

DISCLAIMER:
This report contains a machine learning prediction.
It does not independently verify the article.
"""

        st.download_button(
            "📥 Download Analysis Report",
            data=report,
            file_name="news_analysis_report.txt",
            mime="text/plain"
        )

# ---------------- DASHBOARD ----------------

elif page == "Dashboard":

    st.subheader("📊 Prediction Dashboard")

    history = st.session_state.history

    if not history:

        st.info(
            "Analyze news articles to generate dashboard statistics."
        )

    else:

        history_df = pd.DataFrame(history)

        total = len(history_df)

        fake_count = (
            history_df["Prediction"] == "FAKE NEWS"
        ).sum()

        real_count = (
            history_df["Prediction"] == "REAL NEWS"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Articles Analyzed",
            total
        )

        col2.metric(
            "Fake Predictions",
            fake_count
        )

        col3.metric(
            "Real Predictions",
            real_count
        )

        st.subheader("📈 Prediction Distribution")

        chart_df = pd.DataFrame({

            "Category": ["Fake News", "Real News"],

            "Count": [fake_count, real_count]

        })

        st.bar_chart(
            chart_df.set_index("Category")
        )

        st.subheader("🕒 Analysis History")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_data = history_df.to_csv(index=False)

        st.download_button(
            "📥 Download History CSV",
            data=csv_data,
            file_name="news_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            if "last_result" in st.session_state:
                del st.session_state.last_result

            if "last_text" in st.session_state:
                del st.session_state.last_text

            st.rerun()

# ---------------- ABOUT ----------------

elif page == "About Project":

    st.subheader("📚 About This Project")

    st.markdown(
        """
        ### AI Fake News Detection System

        This project uses Machine Learning and Natural
        Language Processing to classify news articles.

        **Technologies used:**

        - Python
        - Streamlit
        - Scikit-learn
        - TF-IDF Vectorization
        - Logistic Regression
        - Pandas
        - Matplotlib
        - Joblib

        **Model workflow:**

        1. Collect fake and real news datasets.
        2. Clean and preprocess article text.
        3. Convert text into TF-IDF features.
        4. Train Logistic Regression.
        5. Predict news categories.
        6. Display probability estimates.

        **Dataset labels:**

        - 0 = Fake
        - 1 = Real

        **Important limitation:**

        The model learns patterns from its training dataset.
        It does not access live news sources or independently
        verify claims. Predictions may be incorrect.
        """
    )

    st.info(
        "For academic demonstration only. "
        "A prediction should not be treated as a verified fact."
    )

# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "AI Fake News Detection | NLP + Machine Learning | "
    "Educational Project"
)
