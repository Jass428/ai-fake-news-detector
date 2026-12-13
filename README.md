# 📰 Fake News Detector

A Python machine-learning project that classifies news text as likely **FAKE** or **REAL** using TF-IDF and Logistic Regression.

> Important: This is an educational text classifier. It does not fact-check claims and its prediction should not be treated as proof.

## Project Structure

```text
fake-news-detector/
├── data/
│   ├── Fake.csv
│   └── True.csv
├── models/
├── train.py
├── predict.py
├── app.py
├── requirements.txt
└── .gitignore
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Place your labeled dataset files at:

```text
data/Fake.csv
data/True.csv
```

The files should contain at least `title` and `text` columns.

## Train

```bash
python train.py
```

This creates:

```text
models/fake_news_model.pkl
```

## Command-Line Prediction

```bash
python predict.py
```

## Run the Web App

```bash
streamlit run app.py
```

## Model

The baseline uses:

- Text cleaning
- TF-IDF vectorization
- Unigrams and bigrams
- Logistic Regression
- 80/20 stratified train/test split

## Limitations

The model learns patterns in its training data. It can be wrong, biased by the dataset, and affected by changes in writing style or news topics. It should not be used as a substitute for professional fact-checking.
