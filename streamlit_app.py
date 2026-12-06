"""Automated Fake vs. Real News & SMS Scam Checker (Streamlit app)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.classifier import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    MessageTrustModel,
    PredictionResult,
    load_dataset,
    load_or_train_default_model,
    predict_message,
    train_model,
)

SAMPLE_MESSAGES: dict[str, str] = {
    "Fake delivery SMS": (
        "India Post: Your parcel IN8849201 is held at customs. Pay Rs 25 redelivery fee "
        "immediately at http://bit.ly/indiapost-verify-fee to avoid return."
    ),
    "Lottery claim": (
        "CONGRATULATIONS! Your mobile number won $500,000 in the Mega Lucky Draw! "
        "Send your name, address, and bank details immediately to claim your prize."
    ),
    "WhatsApp health hoax": (
        "URGENT HEALTH ALERT: WHO confirmed cold water after meals causes instant heart attacks! "
        "Doctors are hiding this truth. Forward to 10 family groups immediately to save a life."
    ),
    "Bank KYC phishing": (
        "Dear Customer, your bank account will be blocked today! Update your PAN card and KYC "
        "within 2 hours at http://sbi-kyc-update-online.in or your account will be frozen."
    ),
    "Real bank OTP": (
        "Your OTP for logging into NetBanking is 482910. Valid for 5 minutes. "
        "Never share your OTP, PIN, or password with anyone, including bank employees."
    ),
    "Real news brief": (
        "Reuters: The central bank kept benchmark interest rates unchanged at its quarterly "
        "policy meeting on Wednesday, citing steady inflation and moderate job growth."
    ),
}


@st.cache_resource
def get_default_model() -> MessageTrustModel:
    """Load or train the default TF-IDF + Naive Bayes model once per server process."""
    return load_or_train_default_model(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH)


def _init_session_state() -> None:
    st.session_state.setdefault("message_input", "")
    st.session_state.setdefault("last_checked_text", "")
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("custom_model", None)


def _active_model() -> MessageTrustModel:
    custom = st.session_state.get("custom_model")
    if isinstance(custom, MessageTrustModel):
        return custom
    return get_default_model()


def _record_check(text: str, result: PredictionResult) -> None:
    st.session_state["last_checked_text"] = text
    st.session_state["last_result"] = result
    snippet = text.strip().replace("\n", " ")
    if len(snippet) > 90:
        snippet = snippet[:87] + "..."
    entry = {
        "Message": snippet,
        "Trust score": f"{result.trust_score}/100",
        "Verdict": result.verdict_headline,
        "Category": result.predicted_category,
    }
    history: list[dict[str, str]] = st.session_state["history"]
    if not history or history[0]["Message"] != entry["Message"]:
        history.insert(0, entry)
        del history[10:]


def _on_sample_selected() -> None:
    choice = st.session_state.get("sample_pill")
    if choice and choice in SAMPLE_MESSAGES:
        sample_text = SAMPLE_MESSAGES[choice]
        st.session_state["message_input"] = sample_text
        result = predict_message(_active_model(), sample_text)
        _record_check(sample_text, result)


def _on_clear_clicked() -> None:
    st.session_state["message_input"] = ""
    st.session_state["sample_pill"] = None
    st.session_state["last_checked_text"] = ""
    st.session_state["last_result"] = None


def _render_result(result: PredictionResult) -> None:
    with st.container(border=True):
        if result.risk_tier == "high_risk":
            st.badge("High risk — likely scam or fake", icon=":material/gpp_bad:", color="red")
            st.error(result.verdict_headline, icon=":material/warning:")
        elif result.risk_tier == "caution":
            st.badge("Uncertain — verify before sharing", icon=":material/help:", color="orange")
            st.warning(result.verdict_headline, icon=":material/info:")
        else:
            st.badge("Likely trustworthy", icon=":material/verified_user:", color="green")
            st.success(result.verdict_headline, icon=":material/check_circle:")

        susp_pct = round(result.suspicious_prob * 100)
        col1, col2, col3 = st.columns(3)
        col1.metric("Trust score", f"{result.trust_score} / 100")
        col2.metric("Scam / fake likelihood", f"{susp_pct}%")
        col3.metric("Message type", result.predicted_category)

        st.subheader("Signals found in this message", icon=":material/fact_check:")
        if result.red_flags:
            for flag in result.red_flags:
                if flag.severity == "high":
                    st.markdown(f":red-badge[High risk] **{flag.title}** — {flag.detail}")
                elif flag.severity == "medium":
                    st.markdown(f":orange-badge[Watch out] **{flag.title}** — {flag.detail}")
                else:
                    st.markdown(f":green-badge[Trust signal] **{flag.title}** — {flag.detail}")
        else:
            st.caption("No obvious phishing links, urgent threats, or chain-forward phrases detected.")

        st.subheader("What to do next", icon=":material/shield:")
        for tip in result.safety_tips:
            st.markdown(f"- {tip}")

        if result.token_impacts:
            st.subheader("Word patterns influencing the score", icon=":material/query_stats:")
            st.caption(
                "Positive bars pushed the Naive Bayes score toward Phishing / Fake Forward; "
                "negative bars pushed toward Legitimate."
            )
            impact_df = pd.DataFrame(
                [
                    {
                        "Word or phrase": item.term,
                        "Impact": item.weight,
                        "Signal": item.direction,
                    }
                    for item in result.token_impacts
                ]
            )
            chart = (
                alt.Chart(impact_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Impact:Q", title="Naive Bayes log-likelihood contribution"),
                    y=alt.Y("Word or phrase:N", sort="-x", title=None),
                    color=alt.Color(
                        "Signal:N",
                        scale=alt.Scale(
                            domain=["Suspicious", "Legitimate"],
                            range=["#DC2626", "#16A34A"],
                        ),
                        legend=alt.Legend(title="Direction"),
                    ),
                    tooltip=["Word or phrase", "Signal", "Impact"],
                )
                .properties(height=max(160, len(impact_df) * 28))
            )
            st.altair_chart(chart)


def _render_check_tab(model: MessageTrustModel) -> None:
    st.caption(
        "Try a common family message example below, or paste any forwarded WhatsApp message, "
        "delivery SMS, or news claim."
    )

    st.pills(
        "Try an example",
        options=list(SAMPLE_MESSAGES.keys()),
        selection_mode="single",
        key="sample_pill",
        on_change=_on_sample_selected,
    )

    message_text = st.text_area(
        "Paste message or SMS text",
        key="message_input",
        height=150,
        placeholder=(
            "Example: URGENT: Your parcel is held at customs. "
            "Pay Rs 25 redelivery fee at http://bit.ly/..."
        ),
    )

    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button(
            "Clear",
            icon=":material/delete_sweep:",
            key="clear_btn",
            on_click=_on_clear_clicked,
        )
        check_clicked = st.button(
            "Check message",
            type="primary",
            icon=":material/verified_user:",
            key="check_btn",
        )

    if check_clicked:
        if not message_text.strip():
            st.warning("Paste a message or pick an example above before checking.", icon=":material/info:")
        else:
            result = predict_message(model, message_text)
            _record_check(message_text, result)

    last_result = st.session_state.get("last_result")
    if isinstance(last_result, PredictionResult):
        _render_result(last_result)

    history: list[dict[str, str]] = st.session_state.get("history", [])
    if history:
        with st.expander("Recent checks in this session", icon=":material/history:"):
            st.dataframe(pd.DataFrame(history), hide_index=True)


def _render_model_tab(model: MessageTrustModel) -> None:
    m = model.metrics
    with st.container(border=True):
        st.subheader("Active classifier", icon=":material/model_training:")
        st.caption(f"Dataset: {model.dataset_name} ({m.suspicious_count} suspicious, {m.legitimate_count} legitimate)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m.accuracy:.0%}")
        c2.metric("Precision", f"{m.precision:.0%}")
        c3.metric("Recall", f"{m.recall:.0%}")
        c4.metric("F1 score", f"{m.f1:.0%}")

    with st.container(border=True):
        st.subheader("Train on a Kaggle CSV dataset", icon=":material/upload_file:")
        st.caption(
            "Upload a Kaggle SMS Spam (`v1`, `v2`) or Fake/Real News (`title`/`text`, `label`) CSV "
            "to retrain the Scikit-learn TF-IDF + Naive Bayes model right in your browser."
        )
        uploaded = st.file_uploader(
            "Choose a CSV dataset",
            type=["csv"],
            key="kaggle_csv_uploader",
        )
        if uploaded is not None:
            try:
                custom_df = load_dataset(uploaded)
                custom_model = train_model(custom_df, dataset_name=uploaded.name)
                st.session_state["custom_model"] = custom_model
                st.success(
                    f"Trained on {len(custom_df)} messages from {uploaded.name} "
                    f"(holdout accuracy: {custom_model.metrics.accuracy:.0%}).",
                    icon=":material/check_circle:",
                )
            except ValueError as exc:
                st.error(str(exc), icon=":material/error:")

        if st.session_state.get("custom_model") is not None:
            if st.button("Reset to built-in dataset", icon=":material/restart_alt:", key="reset_model_btn"):
                st.session_state["custom_model"] = None
                st.rerun()

    with st.expander("How it works in 15 lines of Scikit-learn", icon=":material/code:"):
        st.code(
            '''import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/messages.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
)
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("nb", MultinomialNB(alpha=0.25, fit_prior=False)),
])
model.fit(X_train, y_train)
print(f"Accuracy: {model.score(X_test, y_test):.1%}")''',
            language="python",
        )


st.set_page_config(
    page_title="Message trust checker",
    page_icon=":material/verified_user:",
    layout="centered",
)

_init_session_state()
active_model = _active_model()

st.title("Message trust checker", anchor=False)
st.caption(
    "Spot fake WhatsApp forwards, lottery claims, and delivery or bank SMS scams using TF-IDF + Naive Bayes."
)

check_tab, model_tab = st.tabs(
    ["Check message", "Model & Kaggle data"],
    key="main_tabs",
    on_change="rerun",
)

with check_tab:
    _render_check_tab(active_model)

if model_tab.open:
    with model_tab:
        _render_model_tab(active_model)
