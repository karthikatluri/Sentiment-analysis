# 🧠 Sentiment Analysis — Streamlit App

XGBoost + VADER sentiment classifier deployed as an interactive web app.

---

## 📁 Project Structure

```
sentiment_app/
├── app.py                  # Main Streamlit application
├── train_and_save.py       # Script to train & export best_pipeline.pkl
├── requirements.txt        # Python dependencies
├── best_pipeline.pkl       # Trained model (generated after training)
└── .streamlit/
    └── config.toml         # App theme & server settings
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (run once)
Place your dataset (`dataset -P582.xlsx`) in the project folder, then:
```bash
python train_and_save.py --data "dataset -P582.xlsx" --n_iter 10
```
This will create `best_pipeline.pkl`.

### 3. Run the app
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501**

---

## 🚀 Deploy to Streamlit Cloud

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Point to your repo, branch, and `app.py`
4. Upload `best_pipeline.pkl` via the **Secrets / Files** panel, OR use the in-app uploader

> **Note:** The app works without the `.pkl` for VADER-only predictions. The XGBoost model prediction requires uploading the pkl via the sidebar.

---

## 🌐 App Features

| Feature | Description |
|---------|-------------|
| **Predict tab** | Enter any text → get VADER gauge + XGBoost label |
| **Dataset Explorer** | Upload your `.xlsx`/`.csv` → charts & VADER scores |
| **Model Info** | Pipeline architecture, hyperparameter search space |
| **Model upload** | Upload `.pkl` via sidebar at runtime |

---

## 🛠️ Tech Stack

- **Streamlit** — UI framework
- **XGBoost** — Classifier
- **TF-IDF** — Text vectorizer
- **VADER** — Auto-labelling + real-time scoring
- **Plotly** — Interactive charts
- **scikit-learn** — Pipeline & preprocessing
