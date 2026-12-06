# Automated Fake vs. Real News & SMS Scam Checker

A lightweight Python + Scikit-learn + Streamlit web app to help families spot forwarded WhatsApp hoaxes, lottery claims, bank/KYC phishing alerts, and fake delivery SMS messages.

## Features

- **Instant trust score & verdict**: Paste any SMS, WhatsApp forward, or news snippet to get a likelihood verdict (e.g., `98% likely SMS Scam / Phishing`) and a `0–100` trust score.
- **TF-IDF + Naive Bayes explainability**: Shows the exact words and phrases in the message that pushed the Scikit-learn `MultinomialNB` model toward **Suspicious** or **Legitimate**.
- **Red-flag checklist & safety advice**: Highlights shortened/suspicious links, OTP/PIN/KYC asks, urgency traps, prize bait, and chain-forward phrasing.
- **Kaggle dataset support**: Works out of the box with `data/messages.csv`, and lets you upload any Kaggle SMS Spam (`v1`/`v2`) or Fake/Real News CSV directly in the **Model & Kaggle data** tab (or via `train.py`).

## Quick Start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Optional CLI Training

Train or retrain on the bundled dataset or a downloaded Kaggle CSV:

```bash
python train.py --dataset data/messages.csv
```

### Run Tests

```bash
python -m unittest discover -s tests -v
```
