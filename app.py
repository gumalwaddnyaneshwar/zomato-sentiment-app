"""
Zomato Review Sentiment Predictor - Streamlit App (Professional UI)
---------------------------------------------------------------------
Loads the 3 saved .pkl files (model + 2 vectorizers) from the capstone
notebook and lets you test any review text live, or batch-score a CSV.

HOW TO RUN:
    1. Put this file (app.py) in the SAME folder as:
         - best_sentiment_model.pkl
         - word_tfidf_vectorizer.pkl
         - char_tfidf_vectorizer.pkl
    2. In Anaconda Prompt / terminal (with your 'zomato' env activated):
         pip install -r requirements.txt
         streamlit run app.py
    3. It opens automatically in your browser at http://localhost:8501
"""

import re
import pickle
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from scipy.sparse import hstack, csr_matrix

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Zomato Sentiment AI",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS - professional dark-accented theme
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #d1112b 0%, #8e0e21 100%);
        padding: 2.2rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 24px rgba(209,17,43,0.25);
    }
    .hero h1 {
        color: white;
        font-weight: 800;
        font-size: 2.1rem;
        margin: 0;
    }
    .hero p {
        color: #ffe3e6;
        font-size: 1.02rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #eee;
        border-radius: 14px;
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #d1112b;
    }
    .metric-card .label {
        font-size: 0.82rem;
        color: #666;
        margin-top: 2px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    /* Result banner */
    .result-banner {
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin: 1rem 0;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        color: white;
    }
    .result-positive { background: linear-gradient(135deg, #16a34a, #15803d); }
    .result-negative { background: linear-gradient(135deg, #dc2626, #991b1b); }
    .result-neutral  { background: linear-gradient(135deg, #d97706, #b45309); }

    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        color: #888;
        font-size: 0.85rem;
        border-top: 1px solid #eee;
        margin-top: 2rem;
    }
    .footer a { color: #d1112b; text-decoration: none; font-weight: 600; }

    section[data-testid="stSidebar"] {
    background-color: #fafafa;
}
    section[data-testid="stSidebar"] * {
    color: #1a1a1a !important;
}
    section[data-testid="stSidebar"] a {
    color: #d1112b !important;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# NLTK SETUP (cached)
# ============================================================
@st.cache_resource
def setup_nltk():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    return set(stopwords.words('english')), WordNetLemmatizer(), SentimentIntensityAnalyzer()

stop_words, lemmatizer, sia = setup_nltk()

# ============================================================
# LOAD MODEL ARTIFACTS (cached)
# ============================================================
@st.cache_resource
def load_artifacts():
    with open('best_sentiment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('word_tfidf_vectorizer.pkl', 'rb') as f:
        word_tfidf = pickle.load(f)
    with open('char_tfidf_vectorizer.pkl', 'rb') as f:
        char_tfidf = pickle.load(f)
    return model, word_tfidf, char_tfidf

try:
    model, word_tfidf, char_tfidf = load_artifacts()
    files_loaded = True
except FileNotFoundError:
    files_loaded = False

# ============================================================
# PREPROCESSING - must match training exactly
# ============================================================
def expand_contractions(text):
    contractions = {
        "won't": "will not", "can't": "cannot", "n't": " not", "'re": " are",
        "'s": " is", "'d": " would", "'ll": " will", "'t": " not",
        "'ve": " have", "'m": " am"
    }
    text = str(text)
    for k, v in contractions.items():
        text = text.replace(k, v)
    return text

def clean_for_word_tfidf(review_text):
    cleaned = expand_contractions(review_text).lower()
    cleaned = re.sub(r'[^\w\s]', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    cleaned = ' '.join([lemmatizer.lemmatize(w) for w in cleaned.split()
                         if w not in stop_words and len(w) > 2])
    return cleaned

def predict_sentiment(review_text):
    cleaned = clean_for_word_tfidf(review_text)
    vader = sia.polarity_scores(review_text)

    word_vec = word_tfidf.transform([cleaned])
    char_vec = char_tfidf.transform([review_text.lower()])
    extra_vec = csr_matrix([[vader['compound'], vader['pos'], vader['neg'], vader['neu']]])

    features = hstack([word_vec, char_vec, extra_vec]).tocsr()
    prediction = model.predict(features)[0]
    scores = model.decision_function(features)[0]
    score_dict = dict(zip(model.classes_, scores))
    return prediction, score_dict, vader

def predict_batch(reviews):
    results = []
    for r in reviews:
        pred, scores, vader = predict_sentiment(str(r))
        results.append({
            "Review": r,
            "Predicted Sentiment": pred,
            "Confidence (Positive)": round(scores.get("Positive", 0), 3),
            "Confidence (Neutral)": round(scores.get("Neutral", 0), 3),
            "Confidence (Negative)": round(scores.get("Negative", 0), 3),
        })
    return pd.DataFrame(results)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### 🍽️ About This Project")
    st.markdown(
        "An NLP sentiment classifier trained on **10,000 real Zomato restaurant "
        "reviews**, predicting whether a review is **Positive**, **Neutral**, or "
        "**Negative** directly from the text - no star rating needed."
    )

    st.markdown("### ⚙️ Model Pipeline")
    st.markdown(
        "- Word-level TF-IDF (1-3 grams)\n"
        "- Character-level TF-IDF (3-5 grams)\n"
        "- VADER lexicon sentiment scores\n"
        "- LinearSVC classifier (tuned)"
    )

    st.markdown("### 📊 Test Set Performance")
    perf_col1, perf_col2 = st.columns(2)
    perf_col1.metric("Accuracy", "85.4%")
    perf_col2.metric("Weighted F1", "0.85")

    st.markdown("### 👤 Developer")
    st.markdown(
        "**Dnyaneshwar Gumalwad (Danny)**\n\n"
        "[🔗 LinkedIn](https://linkedin.com/in/dnyaneshwar-gumalwad-491527300) · "
        "[💻 GitHub](https://github.com/gumalwaddnyaneshwar)"
    )

    st.markdown("---")
    st.caption("⚠️ This is a student ML capstone project for demonstration purposes, not an official Zomato product.")

# ============================================================
# HERO HEADER
# ============================================================
st.markdown("""
<div class="hero">
    <h1>🍽️ Zomato Review Sentiment AI</h1>
    <p>Instantly analyze restaurant review sentiment using a custom-trained NLP model - 85.4% test accuracy</p>
</div>
""", unsafe_allow_html=True)

if not files_loaded:
    st.error(
        "⚠️ **Model files not found.** Make sure `best_sentiment_model.pkl`, "
        "`word_tfidf_vectorizer.pkl`, and `char_tfidf_vectorizer.pkl` are in the "
        "same folder as `app.py`, then restart the app."
    )
    st.stop()

# Top metric strip
m1, m2, m3, m4 = st.columns(4)
for col, val, label in zip(
    [m1, m2, m3, m4],
    ["10,000", "100", "3-Class", "85.4%"],
    ["Reviews Trained On", "Restaurants Covered", "Positive / Neutral / Negative", "Test Accuracy"]
):
    col.markdown(f"""<div class="metric-card"><div class="value">{val}</div><div class="label">{label}</div></div>""", unsafe_allow_html=True)

st.write("")

# ============================================================
# TABS: Single Prediction | Batch CSV | Model Info
# ============================================================
tab1, tab2, tab3 = st.tabs(["✍️ Single Review", "📁 Batch CSV Upload", "📈 Model Details"])

# ---------- TAB 1: SINGLE REVIEW ----------
with tab1:
    left, right = st.columns([3, 2])

    with left:
        sample_reviews = {
            "-- Type your own review --": "",
            "😊 Positive example": "The food was absolutely delicious and the staff were very friendly! Will definitely come back.",
            "😠 Negative example": "Worst service ever, waited 2 hours and the food was cold when it finally arrived.",
            "😐 Neutral example": "It was okay, nothing special but not bad either. Average experience overall.",
        }
        choice = st.selectbox("Quick test with a sample review:", list(sample_reviews.keys()))
        review_input = st.text_area(
            "Or type/paste your own review:",
            value=sample_reviews[choice],
            height=140,
            placeholder="e.g. The ambience was great but the service was a bit slow..."
        )
        predict_clicked = st.button("🔍 Predict Sentiment", type="primary", use_container_width=True)

    with right:
        st.markdown("#### 💡 Tips for best results")
        st.markdown(
            "- Write naturally, as you would on Zomato\n"
            "- Punctuation and capitalization help accuracy\n"
            "- Longer reviews (10+ words) tend to classify more reliably\n"
            "- Mixed sentiment (e.g. one strong positive + one mild negative) can sometimes tip toward the stronger word rather than Neutral - check the confidence chart for close calls"
        )

    if predict_clicked:
        if not review_input.strip():
            st.warning("Please enter a review first.")
        else:
            with st.spinner("Analyzing sentiment..."):
                prediction, score_dict, vader = predict_sentiment(review_input)

            banner_class = {"Positive": "result-positive", "Negative": "result-negative", "Neutral": "result-neutral"}[prediction]
            emoji = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}[prediction]
            st.markdown(f'<div class="result-banner {banner_class}">{emoji} Predicted Sentiment: {prediction}</div>', unsafe_allow_html=True)

            c1, c2 = st.columns([3, 2])
            with c1:
                st.markdown("##### Model Confidence by Class")
                colors = {"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"}
                sorted_items = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
                fig = go.Figure(go.Bar(
                    x=[v for _, v in sorted_items],
                    y=[k for k, _ in sorted_items],
                    orientation='h',
                    marker_color=[colors[k] for k, _ in sorted_items],
                    text=[f"{v:.2f}" for _, v in sorted_items],
                    textposition='outside'
                ))
                fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                                   xaxis_title="Decision score (higher = stronger signal)",
                                   plot_bgcolor='white', paper_bgcolor='white')
                st.plotly_chart(fig, use_container_width=True)
                st.caption("LinearSVC decision function values - not calibrated probabilities, but show relative confidence.")

            with c2:
                st.markdown("##### VADER Lexicon Breakdown")
                st.metric("Compound Score", f"{vader['compound']:.3f}", help="-1 (very negative) to +1 (very positive)")
                vc1, vc2, vc3 = st.columns(3)
                vc1.metric("Positive", f"{vader['pos']:.2f}")
                vc2.metric("Neutral", f"{vader['neu']:.2f}")
                vc3.metric("Negative", f"{vader['neg']:.2f}")

# ---------- TAB 2: BATCH CSV UPLOAD ----------
with tab2:
    st.markdown("#### Upload a CSV to score many reviews at once")
    st.caption("Your CSV must have a column containing review text.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            col_choice = st.selectbox("Which column contains the review text?", batch_df.columns.tolist())

            if st.button("🚀 Run Batch Prediction", type="primary"):
                with st.spinner(f"Scoring {len(batch_df)} reviews..."):
                    result_df = predict_batch(batch_df[col_choice].astype(str).tolist())

                st.success(f"Scored {len(result_df)} reviews successfully.")

                dist = result_df["Predicted Sentiment"].value_counts()
                d1, d2, d3 = st.columns(3)
                d1.metric("😊 Positive", int(dist.get("Positive", 0)))
                d2.metric("😐 Neutral", int(dist.get("Neutral", 0)))
                d3.metric("😠 Negative", int(dist.get("Negative", 0)))

                st.dataframe(result_df, use_container_width=True, height=400)

                csv_out = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Results as CSV",
                    data=csv_out,
                    file_name=f"sentiment_predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        except Exception as e:
            st.error(f"Couldn't process this file: {e}")
    else:
        st.info("👆 Upload a CSV file to get started, or try the Single Review tab first.")

# ---------- TAB 3: MODEL DETAILS ----------
with tab3:
    st.markdown("#### Model Comparison (from the capstone notebook)")
    comparison_df = pd.DataFrame({
        "Model": ["Logistic Regression", "Naive Bayes", "Random Forest", "Model 4 (Final - deployed here)"],
        "Accuracy": ["78%", "76%", "82%", "85.4%"],
        "Weighted F1": ["0.79", "0.79", "0.79", "0.85"],
        "Notes": [
            "Baseline word TF-IDF",
            "Fast but weaker on Neutral",
            "Best raw accuracy of the 3 baselines",
            "Word+char TF-IDF + VADER features, tuned LinearSVC"
        ]
    })
    st.table(comparison_df)

    st.markdown("#### Why Model 4 was chosen")
    st.markdown(
        "The first three models plateaued around 78-80% weighted F1, with the **Neutral** "
        "class (ambiguous, mixed-sentiment reviews) as the consistent bottleneck. Model 4 "
        "combines word-level and character-level TF-IDF with independent VADER lexicon "
        "sentiment scores, pushing accuracy to **85.4%** - validated with 5-fold cross-validation "
        "to confirm the improvement is real and not a lucky train/test split."
    )

    st.markdown("#### Dataset")
    st.markdown(
        "- **10,000 reviews** across **100 restaurants** in Hyderabad, scraped from Zomato\n"
        "- Sentiment label derived from star rating: ≥4 → Positive, =3 → Neutral, <3 → Negative\n"
        "- Class distribution: ~63% Positive, ~25% Negative, ~12% Neutral"
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="footer">
    Built by <a href="https://github.com/gumalwaddnyaneshwar" target="_blank">Dnyaneshwar Gumalwad</a>
    · Zomato Restaurant Reviews Sentiment Analysis Capstone Project<br>
    Powered by scikit-learn, NLTK VADER, and Streamlit
</div>
""", unsafe_allow_html=True)
