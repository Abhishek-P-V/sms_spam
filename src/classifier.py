"""TF-IDF + Naive Bayes message trust classifier with explainability and red-flag checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "messages.csv"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "scam_detector.joblib"

SUSPICIOUS_LABEL = "suspicious"
LEGITIMATE_LABEL = "legitimate"

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SHORT_OR_SUSPICIOUS_URL_RE = re.compile(
    r"(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|rb\.gy|cutt\.ly|is\.gd|"
    r"https?://[^\s]*\.(?:xyz|top|win|club|info|biz|site|link|online)(?:/|\b)|"
    r"http://[^\s]+)",
    re.IGNORECASE,
)
_URGENCY_RE = re.compile(
    r"\b(?:urgent(?:ly)?|immediately|right away|within \d+\s*(?:hours?|hrs?|minutes?|days?)|"
    r"final warning|last chance|act now|expires?\s*(?:today|tonight|soon)|"
    r"account\s+(?:will be\s+)?(?:blocked|suspended|frozen|closed|deactivated|blacklisted)|"
    r"disconnected|arrest|legal warrant|evacuate)\b",
    re.IGNORECASE,
)
_CREDENTIALS_OR_MONEY_RE = re.compile(
    r"\b(?:otp|pin|mpin|upi\s*pin|cvv|password|kyc|aadhaar|pan\s*card|bank\s*details|"
    r"routing\s*number|card\s*number|gift\s*cards?|registration\s*fee|processing\s*fee|"
    r"redelivery\s*fee|delivery\s*charge|wire|apk)\b",
    re.IGNORECASE,
)
_PRIZE_BAIT_RE = re.compile(
    r"\b(?:congratulations|lottery|lucky\s*draw|mega\s*prize|winner|you\s+(?:have\s+)?won|"
    r"cash\s*reward|claim\s+(?:now|here|your)|free\s+(?:recharge|laptop|iphone|gold|tickets?|"
    r"vouchers?|solar)|giveaway|spin\s*&\s*win)\b",
    re.IGNORECASE,
)
_CHAIN_FORWARD_RE = re.compile(
    r"\b(?:forwarded\s+many\s+times|forward\s+to\s+(?:\d+|all|everyone|every)|"
    r"share\s+(?:with|to)\s+(?:\d+|all|every|loved\s+ones)|share\s+(?:fast|urgently)|"
    r"big\s+pharma|doctors\s+(?:are\s+hiding|hate\s+this|don't\s+want)|"
    r"copy\s+and\s+paste|save\s+(?:a\s+life|lives))\b",
    re.IGNORECASE,
)
_OFFICIAL_NO_SHARE_RE = re.compile(
    r"\b(?:never\s+share\s+(?:your\s+)?(?:otp|pin|code|password)|"
    r"do\s+not\s+(?:share|disclose)\s+(?:this\s+)?(?:otp|code)|"
    r"official\s+(?:mobile\s+)?app|check\s+(?:the\s+)?official)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TokenImpact:
    """Single TF-IDF token or bigram's contribution to the Naive Bayes prediction."""

    term: str
    weight: float
    direction: str  # "Suspicious" or "Legitimate"


@dataclass(frozen=True)
class RedFlag:
    """Heuristic warning sign detected in a message."""

    title: str
    detail: str
    severity: str  # "high" | "medium" | "positive"


@dataclass(frozen=True)
class PredictionResult:
    """Complete classification and explanation result for one input message."""

    suspicious_prob: float
    trust_score: int
    predicted_label: str
    predicted_category: str
    verdict_headline: str
    risk_tier: str  # "high_risk" | "caution" | "likely_safe"
    token_impacts: list[TokenImpact] = field(default_factory=list)
    red_flags: list[RedFlag] = field(default_factory=list)
    safety_tips: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Holdout validation summary for the trained TF-IDF + Naive Bayes model."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    train_size: int
    test_size: int
    suspicious_count: int
    legitimate_count: int


@dataclass
class MessageTrustModel:
    """Trained Naive Bayes text classification bundle."""

    binary_pipeline: Pipeline
    category_pipeline: Pipeline | None
    metrics: EvaluationMetrics
    dataset_name: str = "Built-in family scam & fake news dataset"
    categories: list[str] = field(default_factory=list)


def _normalize_binary_label(raw_value: Any) -> str | None:
    """Map common Kaggle spam / fake news labels onto 'suspicious' or 'legitimate'."""
    if pd.isna(raw_value):
        return None
    text = str(raw_value).strip().lower()
    if text in {SUSPICIOUS_LABEL, "spam", "scam", "phishing", "fake", "hoax", "fraud", "unreliable", "1"}:
        return SUSPICIOUS_LABEL
    if text in {LEGITIMATE_LABEL, "ham", "real", "legit", "genuine", "reliable", "not spam", "safe", "0"}:
        return LEGITIMATE_LABEL
    if "fake" in text or "spam" in text or "scam" in text or "phish" in text or "hoax" in text:
        return SUSPICIOUS_LABEL
    if "real" in text or "ham" in text or "legit" in text or "true" in text:
        return LEGITIMATE_LABEL
    return None


def load_dataset(source: str | Path | Any) -> pd.DataFrame:
    """Load built-in or Kaggle-style CSV datasets into normalized ['text', 'label', 'category'] columns."""
    try:
        df = pd.read_csv(source)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")

    df = df.dropna(how="all").copy()
    col_map = {c.strip().lower(): c for c in df.columns}

    # Resolve text column
    text_col = None
    for candidate in ("text", "message", "sms", "v2", "content", "body", "headline", "title"):
        if candidate in col_map:
            text_col = col_map[candidate]
            break

    if text_col is None:
        raise ValueError(
            "Could not find a text column. Expected one of: text, message, sms, v2, content, body, title."
        )

    # Combine title + text when both exist (common in Kaggle Fake News datasets)
    if "title" in col_map and "text" in col_map and col_map["title"] != text_col:
        combined_text = (
            df[col_map["title"]].fillna("").astype(str).str.strip()
            + " — "
            + df[col_map["text"]].fillna("").astype(str).str.strip()
        )
    else:
        combined_text = df[text_col].fillna("").astype(str).str.strip()

    # Resolve label column
    label_col = None
    for candidate in ("label", "v1", "class", "category", "target", "is_fake", "spam"):
        if candidate in col_map:
            label_col = col_map[candidate]
            break

    if label_col is None:
        raise ValueError(
            "Could not find a label column. Expected one of: label, v1, class, category, target."
        )

    normalized_labels = df[label_col].apply(_normalize_binary_label)

    # Preserve optional category column if distinct and informative
    if "category" in col_map and col_map["category"] != label_col:
        categories = df[col_map["category"]].fillna("").astype(str).str.strip()
    else:
        categories = normalized_labels.map(
            lambda lbl: "Suspicious / Spam" if lbl == SUSPICIOUS_LABEL else "Legitimate"
        )

    cleaned = pd.DataFrame(
        {
            "text": combined_text,
            "label": normalized_labels,
            "category": categories,
        }
    )
    cleaned = cleaned[(cleaned["text"].str.len() > 2) & cleaned["label"].notna()].drop_duplicates(
        subset=["text"]
    )
    cleaned = cleaned.reset_index(drop=True)

    if len(cleaned) < 10 or cleaned["label"].nunique() < 2:
        raise ValueError(
            "Dataset must contain at least 10 valid rows across both suspicious and legitimate classes."
        )

    return cleaned


def build_tfidf_nb_pipeline(alpha: float = 0.25) -> Pipeline:
    """Create the Scikit-learn TF-IDF + Multinomial Naive Bayes pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            ("nb", MultinomialNB(alpha=alpha, fit_prior=False)),
        ]
    )


def train_model(
    df: pd.DataFrame,
    dataset_name: str = "Built-in family scam & fake news dataset",
    test_size: float = 0.2,
    random_state: int = 42,
) -> MessageTrustModel:
    """Train and evaluate the binary and category TF-IDF + Naive Bayes models."""
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    eval_pipeline = build_tfidf_nb_pipeline()
    eval_pipeline.fit(X_train, y_train)
    y_pred = eval_pipeline.predict(X_test)

    metrics = EvaluationMetrics(
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, pos_label=SUSPICIOUS_LABEL, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, pos_label=SUSPICIOUS_LABEL, zero_division=0)),
        f1=float(f1_score(y_test, y_pred, pos_label=SUSPICIOUS_LABEL, zero_division=0)),
        train_size=len(X_train),
        test_size=len(X_test),
        suspicious_count=int((y == SUSPICIOUS_LABEL).sum()),
        legitimate_count=int((y == LEGITIMATE_LABEL).sum()),
    )

    # Fit final pipeline on full dataset for best runtime accuracy
    final_pipeline = build_tfidf_nb_pipeline()
    final_pipeline.fit(X, y)

    category_pipeline: Pipeline | None = None
    unique_categories = sorted(c for c in df["category"].dropna().unique() if c)
    if len(unique_categories) >= 2:
        category_pipeline = build_tfidf_nb_pipeline()
        category_pipeline.fit(X, df["category"].astype(str))

    return MessageTrustModel(
        binary_pipeline=final_pipeline,
        category_pipeline=category_pipeline,
        metrics=metrics,
        dataset_name=dataset_name,
        categories=unique_categories,
    )


def detect_red_flags(text: str) -> list[RedFlag]:
    """Identify transparent pattern-based phishing, hoax, and trust signals."""
    flags: list[RedFlag] = []

    if _SHORT_OR_SUSPICIOUS_URL_RE.search(text):
        flags.append(
            RedFlag(
                title="Suspicious or shortened link",
                detail="Contains a shortened URL, unencrypted http:// link, or high-risk domain extension.",
                severity="high",
            )
        )
    elif _URL_RE.search(text):
        flags.append(
            RedFlag(
                title="External web link included",
                detail="Verify the domain carefully before tapping—official services rarely ask for urgent action via random links.",
                severity="medium",
            )
        )

    if _CREDENTIALS_OR_MONEY_RE.search(text):
        flags.append(
            RedFlag(
                title="Asks for sensitive details or fees",
                detail="Mentions OTP, PIN, CVV, KYC/PAN/Aadhaar verification, APKs, or upfront processing fees.",
                severity="high",
            )
        )

    if _URGENCY_RE.search(text):
        flags.append(
            RedFlag(
                title="High-pressure urgency",
                detail="Uses countdowns or threats (e.g., account blocked, power cut, arrest) to rush you into acting.",
                severity="high",
            )
        )

    if _PRIZE_BAIT_RE.search(text):
        flags.append(
            RedFlag(
                title="Unexpected prize or freebie claim",
                detail="Promises lottery winnings, free recharges, gifts, or giveaways—a classic bait pattern.",
                severity="high",
            )
        )

    if _CHAIN_FORWARD_RE.search(text):
        flags.append(
            RedFlag(
                title="Chain-forward / viral rumor phrasing",
                detail="Asks you to forward to multiple contacts or makes sensational claims without a verifiable source.",
                severity="medium",
            )
        )

    if _OFFICIAL_NO_SHARE_RE.search(text) and not _SHORT_OR_SUSPICIOUS_URL_RE.search(text):
        flags.append(
            RedFlag(
                title="Warns against sharing codes / points to official app",
                detail="Legitimate institutions remind users never to share OTPs or PINs and avoid login links.",
                severity="positive",
            )
        )

    return flags


def _extract_token_impacts(pipeline: Pipeline, text: str, top_k: int = 8) -> list[TokenImpact]:
    """Compute per-token Naive Bayes log-likelihood contributions present in the input text."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    classifier: MultinomialNB = pipeline.named_steps["nb"]

    classes = list(classifier.classes_)
    if SUSPICIOUS_LABEL not in classes or LEGITIMATE_LABEL not in classes:
        return []

    susp_idx = classes.index(SUSPICIOUS_LABEL)
    legit_idx = classes.index(LEGITIMATE_LABEL)

    tfidf_vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    log_ratio = classifier.feature_log_prob_[susp_idx] - classifier.feature_log_prob_[legit_idx]

    impacts: list[TokenImpact] = []
    for col_idx, tfidf_val in zip(tfidf_vec.indices, tfidf_vec.data):
        contribution = float(tfidf_val * log_ratio[col_idx])
        if abs(contribution) < 1e-4:
            continue
        impacts.append(
            TokenImpact(
                term=str(feature_names[col_idx]),
                weight=round(contribution, 4),
                direction="Suspicious" if contribution > 0 else "Legitimate",
            )
        )

    impacts.sort(key=lambda item: abs(item.weight), reverse=True)
    return impacts[:top_k]


def _build_safety_tips(risk_tier: str, red_flags: list[RedFlag]) -> list[str]:
    """Generate practical, family-friendly next steps tailored to the detected signals."""
    if risk_tier == "likely_safe":
        return [
            "Even when a message looks trustworthy, avoid tapping unexpected login links—open the official app directly if unsure.",
            "For bank or delivery updates, double-check inside your official banking or shopping app.",
        ]

    tips: list[str] = []
    flag_titles = {flag.title for flag in red_flags}

    if "Suspicious or shortened link" in flag_titles or "External web link included" in flag_titles:
        tips.append("Do not tap the link in the message. Type the official website address yourself or open the official app.")
    if "Asks for sensitive details or fees" in flag_titles:
        tips.append("Never share OTPs, UPI PINs, ATM PINs, CVVs, or pay small 'redelivery/verification' fees.")
    if "Chain-forward / viral rumor phrasing" in flag_titles:
        tips.append("Do not forward unverified claims to family groups. Cross-check with WHO, government portals, or trusted news outlets.")
    if "High-pressure urgency" in flag_titles:
        tips.append("Pause before reacting—scammers create fake deadlines so you won't verify with family or your bank.")
    if not tips:
        tips.append("Verify the claim independently through an official helpline or trusted news source before replying or forwarding.")

    return tips


def predict_message(model: MessageTrustModel, text: str) -> PredictionResult:
    """Classify a pasted SMS, WhatsApp forward, or news snippet."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please paste a message or news snippet before checking.")

    classes = list(model.binary_pipeline.classes_)
    probs = model.binary_pipeline.predict_proba([cleaned])[0]
    susp_idx = classes.index(SUSPICIOUS_LABEL)
    suspicious_prob = float(np.clip(probs[susp_idx], 0.0, 1.0))
    suspicious_pct = round(suspicious_prob * 100)
    trust_score = max(0, min(100, 100 - suspicious_pct))

    predicted_label = SUSPICIOUS_LABEL if suspicious_prob >= 0.5 else LEGITIMATE_LABEL

    predicted_category = "Legitimate"
    if model.category_pipeline is not None:
        cat_pred = str(model.category_pipeline.predict([cleaned])[0])
        if predicted_label == SUSPICIOUS_LABEL and cat_pred == "Legitimate":
            predicted_category = "Suspicious / Fake Forward"
        elif predicted_label == LEGITIMATE_LABEL:
            predicted_category = "Legitimate"
        else:
            predicted_category = cat_pred
    elif predicted_label == SUSPICIOUS_LABEL:
        predicted_category = "Phishing / Fake Forward"

    if suspicious_pct >= 70:
        risk_tier = "high_risk"
        verdict_headline = f"{suspicious_pct}% likely {predicted_category}"
    elif suspicious_pct >= 45:
        risk_tier = "caution"
        verdict_headline = f"{suspicious_pct}% suspicious — verify before trusting or forwarding"
    else:
        risk_tier = "likely_safe"
        verdict_headline = f"{trust_score}% likely Legitimate / Trustworthy"

    token_impacts = _extract_token_impacts(model.binary_pipeline, cleaned)
    red_flags = detect_red_flags(cleaned)
    safety_tips = _build_safety_tips(risk_tier, red_flags)

    return PredictionResult(
        suspicious_prob=suspicious_prob,
        trust_score=trust_score,
        predicted_label=predicted_label,
        predicted_category=predicted_category,
        verdict_headline=verdict_headline,
        risk_tier=risk_tier,
        token_impacts=token_impacts,
        red_flags=red_flags,
        safety_tips=safety_tips,
    )


def save_model(model: MessageTrustModel, path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Persist trained model bundle to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_or_train_default_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    force_retrain: bool = False,
) -> MessageTrustModel:
    """Load saved joblib model if current, otherwise train from the bundled dataset."""
    if not force_retrain and model_path.exists():
        dataset_mtime = dataset_path.stat().st_mtime if dataset_path.exists() else 0.0
        if model_path.stat().st_mtime >= dataset_mtime:
            loaded = joblib.load(model_path)
            if isinstance(loaded, MessageTrustModel):
                return loaded

    df = load_dataset(dataset_path)
    model = train_model(df)
    save_model(model, model_path)
    return model
