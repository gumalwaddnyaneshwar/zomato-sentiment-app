# 🍽️ Zomato Restaurant Review Sentiment Analysis

An end-to-end NLP project that predicts whether a restaurant review is **Positive**, **Neutral**, or **Negative** directly from the review text — no star rating needed. Built on 10,000 real Zomato reviews across 100 restaurants in Hyderabad, and deployed as a live, interactive web app.

**🔗 Live App:** [https://zomato-sentiment-app-danny.streamlit.app/]
**💻 GitHub Repo:** [github.com/gumalwaddnyaneshwar/zomato-sentiment-app](https://github.com/gumalwaddnyaneshwar/zomato-sentiment-app)
**📓 Full Notebook:** `Zomato_Sentiment_Analysis_Capstone.ipynb` (in this folder)
**🎥 Video Walkthrough:** [https://drive.google.com/file/d/1Ovnl_NHHG4js-9H_x4jCD50bYRje9Tuw/view?usp=drive_link]

---

## 📌 Project Overview

Restaurant reviews contain rich customer feedback, but reading through thousands of them manually isn't practical. This project builds a machine learning pipeline that automatically classifies review sentiment from raw text, so a business can:
- Instantly flag negative reviews for follow-up
- Track overall customer sentiment without reading every review
- Identify exactly what language drives satisfaction vs. complaints

## 📊 Dataset

- **10,000 reviews** across **100 restaurants** in Hyderabad, scraped from Zomato
- Two source files: review text + ratings, and restaurant metadata (cost, cuisine, collections)
- Sentiment label derived from star rating: `≥4 → Positive`, `=3 → Neutral`, `<3 → Negative`
- Class distribution: ~63% Positive, ~25% Negative, ~12% Neutral

## 🔍 What the Project Covers

1. **Exploratory Data Analysis** — 15+ visualizations (rating distribution, word clouds, cost vs. rating, review length patterns, correlation heatmap, and more)
2. **Statistical Hypothesis Testing** — t-tests and Pearson correlation to formally test relationships (e.g. do reviews with photos get higher ratings?)
3. **NLP Preprocessing Pipeline** — contraction expansion, cleaning, stopword removal, lemmatization, tokenization, POS tagging
4. **Feature Engineering** — TF-IDF (word + character n-grams), VADER lexicon sentiment scores
5. **Model Comparison** — 4 models trained and evaluated:

| Model | Accuracy | Weighted F1 |
|---|---|---|
| Logistic Regression | 78% | 0.79 |
| Naive Bayes | 76% | 0.79 |
| Random Forest | 82% | 0.79 |
| **Model 4 (Final)** — Word + Char TF-IDF + VADER + LinearSVC | **85.4%** | **0.85** |

6. **Model Deployment** — final model saved and served through a live Streamlit web app

## 🚀 Why Model 4 Was Chosen

The first three models all plateaued around 78-80% weighted F1, with the **Neutral** class (ambiguous, mixed-sentiment reviews) as the consistent bottleneck. Model 4 combines word-level and character-level TF-IDF with independent VADER lexicon sentiment scores, using a tuned LinearSVC — pushing accuracy to 85.4%, validated with 5-fold cross-validation to confirm the improvement is real and not a lucky train/test split.

**Known limitation:** Train-vs-test analysis shows the model overfits specifically on the Neutral class (0.80 F1 on training data vs. 0.43 on test data), while Positive and Negative generalize well. This is a common challenge in 3-class sentiment analysis, since mixed-sentiment text is inherently harder to generalize than clearly positive or negative language.

## 🖥️ The Deployed App

Built with Streamlit, the live app includes:
- **Single review prediction** with confidence score visualization
- **Batch CSV upload** — score hundreds of reviews at once and download results
- **Model details tab** — full model comparison and methodology, right in the app
- **VADER sentiment breakdown** shown alongside every prediction

## 🛠️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `NLTK (VADER)` · `Matplotlib` / `Seaborn` · `Plotly` · `Streamlit` · `Streamlit Community Cloud`

## 📂 Files in This Project

```
Zomato_Sentiment_Analysis_Capstone.ipynb   → Full analysis notebook (EDA → models → deployment)
Zomato_Restaurant_reviews.csv              → Raw review dataset
Zomato_Restaurant_names_and_Metadata.csv   → Raw restaurant metadata
sample_reviews.csv                         → Sample file for testing batch prediction
app.py                                     → Streamlit application code
requirements.txt                           → Python dependencies
best_sentiment_model.pkl                   → Trained Model 4 (LinearSVC)
word_tfidf_vectorizer.pkl                  → Word-level TF-IDF vectorizer
char_tfidf_vectorizer.pkl                  → Character-level TF-IDF vectorizer
```

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure the 3 `.pkl` files are in the same folder as `app.py`.

## 👤 Author

**Dnyaneshwar Gumalwad (Danny)**
BCA (AI/ML Specialization), JSPM University, Pune

[LinkedIn](https://linkedin.com/in/dnyaneshwar-gumalwad-491527300) · [GitHub](https://github.com/gumalwaddnyaneshwar)
