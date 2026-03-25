import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# ── NLTK Downloads ──────────────────────────────────────────────────────────
for resource, path in [
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet",   "wordnet"),
    ("sentiment/vader_lexicon", "vader_lexicon"),
    ("tokenizers/punkt",  "punkt"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(path)

# ── Helpers ──────────────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    text  = str(text).lower()
    text  = re.sub(r"[^a-zA-Z\s]", "", text)
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

SENTIMENT_MAP = {0: ("Negative", "😞", "#EF5350"),
                 1: ("Neutral",  "😐", "#FFA726"),
                 2: ("Positive", "😀", "#66BB6A")}

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="🧠",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.title("Sentiment Analysis")
    st.markdown("**XGBoost + VADER**")
    st.divider()
    st.markdown("### About")
    st.info(
        "This app predicts the sentiment of product/review text using an "
        "XGBoost classifier trained with TF-IDF features.\n\n"
        "Sentiment labels are derived via **VADER** and the model is trained "
        "to generalise those labels to new, unseen text."
    )
    st.divider()
    uploaded_model = st.file_uploader("📦 Upload trained model (.pkl)", type=["pkl"])
    uploaded_data  = st.file_uploader("📊 Upload dataset (.xlsx / .csv)", type=["xlsx", "csv"])

# ── Load Model ────────────────────────────────────────────────────────────────
pipeline     = None
model_loaded = False

if uploaded_model:
    try:
        import io
        pipeline     = joblib.load(io.BytesIO(uploaded_model.read()))
        model_loaded = True
        st.sidebar.success("✅ Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"❌ Could not load model: {e}")
elif os.path.exists("best_pipeline.pkl"):
    try:
        pipeline     = joblib.load("best_pipeline.pkl")
        model_loaded = True
    except Exception as e:
        st.sidebar.warning(f"Local model load failed: {e}")

# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📊 Dataset Explorer", "ℹ️ Model Info"])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Predict
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("Sentiment Prediction")

    col_input, col_result = st.columns([3, 2], gap="large")

    with col_input:
        user_input = st.text_area(
            "Enter review / text:",
            height=180,
            placeholder="Type or paste your review here…",
        )

        col_btn1, col_btn2 = st.columns(2)
        predict_clicked = col_btn1.button("🚀 Analyze", use_container_width=True, type="primary")
        clear_clicked   = col_btn2.button("🗑️ Clear",   use_container_width=True)

        if clear_clicked:
            user_input = ""

    with col_result:
        st.markdown("#### Result")
        result_placeholder = st.empty()
        result_placeholder.info("Enter text on the left and click **Analyze**.")

    if predict_clicked:
        if not user_input.strip():
            st.warning("⚠️  Please enter some text before clicking Analyze.")
        else:
            # VADER score (always available)
            analyzer    = SentimentIntensityAnalyzer()
            vader_score = analyzer.polarity_scores(user_input)["compound"]
            if vader_score > 0:
                vader_label = "Positive"
            elif vader_score < 0:
                vader_label = "Negative"
            else:
                vader_label = "Neutral"

            # Model prediction (only if model is loaded)
            cleaned = clean_text(user_input)

            with col_result:
                result_placeholder.empty()

                # VADER gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode  = "gauge+number",
                    value = vader_score,
                    title = {"text": "VADER Compound Score"},
                    gauge = {
                        "axis": {"range": [-1, 1]},
                        "bar":  {"color": "#42A5F5"},
                        "steps": [
                            {"range": [-1,  -0.05], "color": "#EF9A9A"},
                            {"range": [-0.05, 0.05], "color": "#FFF9C4"},
                            {"range": [ 0.05, 1],   "color": "#A5D6A7"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3},
                                      "value": vader_score},
                    },
                    number={"font": {"size": 36}},
                ))
                fig_gauge.update_layout(height=220, margin=dict(t=30, b=0, l=10, r=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

                st.metric("VADER Sentiment", f"{vader_label}")

                if model_loaded and pipeline:
                    pred = pipeline.predict([cleaned])[0]
                    label, emoji, color = SENTIMENT_MAP.get(pred, ("Unknown", "❓", "#999"))
                    st.markdown(
                        f"<div style='background:{color}22;border-left:5px solid {color};"
                        f"padding:12px;border-radius:8px;'>"
                        f"<b>Model Prediction:</b> {emoji} <span style='font-size:1.2rem'>{label}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Upload a trained model (sidebar) to get XGBoost predictions.")

            # Cleaned text expander
            with st.expander("🔎 See cleaned text"):
                st.code(cleaned)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Dataset Explorer
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("Dataset Explorer")

    @st.cache_data(show_spinner="Loading & analyzing data…")
    def load_and_analyze(file_bytes, ext):
        if ext == "csv":
            df = pd.read_csv(file_bytes)
        else:
            df = pd.read_excel(file_bytes)
        df.columns = df.columns.str.lower().str.strip()

        analyzer = SentimentIntensityAnalyzer()
        text_col = next((c for c in ["body", "text", "review", "comment"] if c in df.columns), df.columns[0])

        df["__clean__"]   = df[text_col].astype(str).apply(clean_text)
        df["vader_score"] = df[text_col].astype(str).apply(
            lambda x: analyzer.polarity_scores(x)["compound"]
        )
        df["sentiment"] = df["vader_score"].apply(
            lambda x: "positive" if x > 0.05 else ("negative" if x < -0.05 else "neutral")
        )
        return df, text_col

    if uploaded_data:
        ext = uploaded_data.name.split(".")[-1].lower()
        df, text_col = load_and_analyze(uploaded_data, ext)

        st.markdown(f"**{len(df):,} rows · {len(df.columns)} columns** — text column: `{text_col}`")
        st.dataframe(df[[text_col, "vader_score", "sentiment"]].head(20), use_container_width=True)

        c1, c2 = st.columns(2)

        with c1:
            counts = df["sentiment"].value_counts()
            fig_bar = px.bar(
                x=counts.index, y=counts.values,
                color=counts.index,
                color_discrete_map={"positive":"#66BB6A","neutral":"#FFA726","negative":"#EF5350"},
                labels={"x":"Sentiment","y":"Count"},
                title="Sentiment Distribution",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            fig_pie = px.pie(
                values=counts.values, names=counts.index,
                color=counts.index,
                color_discrete_map={"positive":"#66BB6A","neutral":"#FFA726","negative":"#EF5350"},
                title="Sentiment Share",
                hole=0.4,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # VADER score histogram
        fig_hist = px.histogram(
            df, x="vader_score", nbins=40, color_discrete_sequence=["#42A5F5"],
            title="Distribution of VADER Compound Scores",
            labels={"vader_score":"Compound Score"},
        )
        fig_hist.add_vline(x=0.05,  line_dash="dash", line_color="green",  annotation_text="Positive threshold")
        fig_hist.add_vline(x=-0.05, line_dash="dash", line_color="red",    annotation_text="Negative threshold")
        st.plotly_chart(fig_hist, use_container_width=True)

        # Optional: rating distribution if column exists
        if "rating" in df.columns:
            fig_rating = px.histogram(
                df, x="rating", color_discrete_sequence=["#AB47BC"],
                title="Rating Distribution",
            )
            st.plotly_chart(fig_rating, use_container_width=True)

    else:
        st.info("⬆️  Upload a dataset using the sidebar to explore it here.")


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Info
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("Model & Pipeline Info")

    st.markdown("""
    ### Pipeline Architecture
    ```
    Raw Text
       │
       ▼
    clean_text()  ← lowercase · remove special chars · lemmatize · remove stopwords
       │
       ▼
    TfidfVectorizer(max_features=1000)
       │
       ▼
    XGBClassifier  ← tuned via RandomizedSearchCV (n_iter=10, cv=3)
       │
       ▼
    Sentiment Label  →  0: Negative · 1: Neutral · 2: Positive
    ```
    """)

    st.markdown("""
    ### Labelling Strategy (VADER)
    VADER compound score thresholds used to auto-label training data:
    | Compound Score | Label    |
    |----------------|----------|
    | > 0            | Positive |
    | < 0            | Negative |
    | = 0            | Neutral  |

    ### Hyperparameter Search Space
    | Parameter | Range |
    |-----------|-------|
    | `n_estimators` | 50 – 500 |
    | `learning_rate` | 0.01 – 0.31 |
    | `max_depth` | 3 – 9 |
    | `subsample` | 0.6 – 1.0 |
    | `colsample_bytree` | 0.6 – 1.0 |
    | `gamma` | 0 – 0.5 |
    | `min_child_weight` | 1 – 9 |
    """)

    if model_loaded and pipeline:
        st.success("✅ Model is loaded and ready.")
        with st.expander("Pipeline parameters"):
            st.json(pipeline.get_params())
    else:
        st.warning("No model loaded. Upload `best_pipeline.pkl` via the sidebar.")
