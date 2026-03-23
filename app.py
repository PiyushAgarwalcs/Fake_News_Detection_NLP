import math
import re
import string
import pickle
import warnings
warnings.filterwarnings('ignore')

import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Inter:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0d0d0d;
    color: #f0f0f0;
}

h1 { font-family: 'Syne', sans-serif !important; font-size: 2.6rem !important; color: #ffffff !important; }
h3 { font-family: 'Syne', sans-serif !important; color: #aaaaaa !important; }

.result-box {
    padding: 24px 28px;
    border-radius: 14px;
    margin-top: 20px;
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    text-align: center;
    letter-spacing: 0.04em;
}
.fake-box { background: #2a0a0a; border: 2px solid #e63946; color: #e63946; }
.real-box { background: #0a2a12; border: 2px solid #2dc653; color: #2dc653; }

.confidence-label {
    font-size: 0.9rem;
    color: #888888;
    text-align: center;
    margin-top: 6px;
}

.stTextArea textarea {
    background-color: #1a1a1a !important;
    color: #f0f0f0 !important;
    border: 1px solid #333 !important;
    border-radius: 10px !important;
    font-size: 0.95rem !important;
}

div.stButton > button {
    width: 100%;
    padding: 14px;
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    background-color: #ffffff;
    color: #0d0d0d;
    border: none;
    border-radius: 10px;
    cursor: pointer;
    transition: background 0.2s;
}
div.stButton > button:hover {
    background-color: #cccccc;
    color: #0d0d0d;
}

.tip-box {
    background-color: #1a1a1a;
    border-left: 3px solid #555;
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 0.82rem;
    color: #888;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# ── Load model & vectorizer ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

try:
    model, vectorizer = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Text cleaner — must match exactly what was used during training ─────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Confidence helper — works for ANY sklearn classifier ──────────────────────
def get_confidence(model, vectorized):
    """
    Returns (confidence_pct, fake_pct, real_pct).

    - Models with predict_proba  (Logistic Regression, Naive Bayes):
        use probabilities directly.
    - Models with only decision_function (PassiveAggressiveClassifier, SVM):
        convert the raw margin score to a 0-100 value via sigmoid.
    """
    if hasattr(model, 'predict_proba'):
        proba      = model.predict_proba(vectorized)[0]
        fake_pct   = proba[0] * 100
        real_pct   = proba[1] * 100
        confidence = max(fake_pct, real_pct)
        return confidence, fake_pct, real_pct

    elif hasattr(model, 'decision_function'):
        score   = float(model.decision_function(vectorized)[0])
        # sigmoid squashes any real number into (0, 1)
        sigmoid = 1 / (1 + math.exp(-abs(score)))
        confidence = sigmoid * 100
        # positive score → model leans Real (class 1)
        # negative score → model leans Fake (class 0)
        if score >= 0:
            real_pct = sigmoid * 100
            fake_pct = (1 - sigmoid) * 100
        else:
            fake_pct = sigmoid * 100
            real_pct = (1 - sigmoid) * 100
        return confidence, fake_pct, real_pct

    else:
        # Model supports neither — return zeros (no confidence shown)
        return 0.0, 0.0, 0.0


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("# 🔍 Fake News Detector")
st.markdown("### Paste a news article below to check if it's real or fake.")
st.markdown("---")

if not model_loaded:
    st.error(
        "⚠️ `model.pkl` or `vectorizer.pkl` not found.\n\n"
        "Make sure both files are in the **same folder** as `app.py`."
    )
    st.stop()

# Show which model is loaded
model_name = type(model).__name__
st.caption(f"Loaded model: **{model_name}**")

news_input = st.text_area(
    label="News Article Text",
    placeholder="Paste the full news article or headline here...",
    height=220,
    label_visibility="collapsed"
)

st.markdown(
    '<div class="tip-box">💡 For best results, paste the full article body. '
    'Headlines alone may be less accurate.</div>',
    unsafe_allow_html=True
)
st.markdown("")

if st.button("Analyze Article"):
    if not news_input.strip():
        st.warning("Please paste some text first.")
    else:
        with st.spinner("Analyzing..."):
            cleaned    = clean_text(news_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]
            confidence, fake_pct, real_pct = get_confidence(model, vectorized)

        # ── Result banner ──────────────────────────────────────────────────────
        if prediction == 0:
            st.markdown(
                '<div class="result-box fake-box">❌ FAKE NEWS</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-box real-box">✅ REAL NEWS</div>',
                unsafe_allow_html=True
            )

        # ── Confidence score ───────────────────────────────────────────────────
        if confidence > 0:
            st.markdown(
                f'<div class="confidence-label">Confidence: {confidence:.1f}%</div>',
                unsafe_allow_html=True
            )

        st.markdown("---")

        # ── Probability breakdown ──────────────────────────────────────────────
        if confidence > 0:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("🟢 Real probability", f"{real_pct:.1f}%")
            with col2:
                st.metric("🔴 Fake probability", f"{fake_pct:.1f}%")
        else:
            st.info("This model type does not support probability scores.")

st.markdown("---")
st.caption(
    f"Model: {model_name} + TF-IDF  •  Trained on the Fake & Real News Dataset"
)