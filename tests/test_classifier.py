"""Unit tests for the TF-IDF + Naive Bayes classifier and dataset loaders."""

from __future__ import annotations

import io
import unittest

from src.classifier import (
    DEFAULT_DATASET_PATH,
    LEGITIMATE_LABEL,
    SUSPICIOUS_LABEL,
    detect_red_flags,
    load_dataset,
    predict_message,
    train_model,
)


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_dataset(DEFAULT_DATASET_PATH)
        cls.model = train_model(cls.df)

    def test_default_dataset_is_balanced_and_high_accuracy(self) -> None:
        self.assertGreaterEqual(len(self.df), 180)
        self.assertGreaterEqual(self.model.metrics.accuracy, 0.85)
        self.assertGreaterEqual(self.model.metrics.f1, 0.85)

    def test_detects_delivery_scam_sms(self) -> None:
        text = (
            "URGENT: Your parcel delivery failed. Update your address and pay Rs 25 "
            "redelivery fee within 12 hours at http://bit.ly/parcel-fee-now"
        )
        result = predict_message(self.model, text)
        self.assertEqual(result.predicted_label, SUSPICIOUS_LABEL)
        self.assertGreaterEqual(result.suspicious_prob, 0.75)
        self.assertLessEqual(result.trust_score, 25)
        self.assertEqual(result.risk_tier, "high_risk")
        self.assertTrue(any(f.severity == "high" for f in result.red_flags))
        self.assertTrue(len(result.token_impacts) > 0)

    def test_detects_fake_whatsapp_forward(self) -> None:
        text = (
            "BREAKING: Cold water after meals causes instant heart attack! "
            "Doctors are hiding this truth. Forward to 10 family groups immediately."
        )
        result = predict_message(self.model, text)
        self.assertEqual(result.predicted_label, SUSPICIOUS_LABEL)
        self.assertGreaterEqual(result.suspicious_prob, 0.7)
        self.assertEqual(result.risk_tier, "high_risk")

    def test_accepts_legitimate_family_message_and_news(self) -> None:
        family_msg = "Hey Mom, I reached the airport safely and will call you when I land at 8 PM!"
        family_res = predict_message(self.model, family_msg)
        self.assertEqual(family_res.predicted_label, LEGITIMATE_LABEL)
        self.assertGreaterEqual(family_res.trust_score, 65)

        news_msg = (
            "Reuters: The central bank kept interest rates unchanged on Wednesday, "
            "citing steady inflation and moderate job growth."
        )
        news_res = predict_message(self.model, news_msg)
        self.assertEqual(news_res.predicted_label, LEGITIMATE_LABEL)
        self.assertGreaterEqual(news_res.trust_score, 65)

    def test_empty_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            predict_message(self.model, "   ")

    def test_red_flag_detector_identifies_official_no_share(self) -> None:
        otp_msg = "Your OTP is 492011. Never share your OTP or PIN with anyone, check the official app."
        flags = detect_red_flags(otp_msg)
        self.assertTrue(any(f.severity == "positive" for f in flags))

    def test_loads_kaggle_v1_v2_spam_csv_format(self) -> None:
        rows = [
            "v1,v2",
            'spam,"Congratulations! You won a $1000 gift card, click http://bit.ly/win now"',
            'spam,"URGENT! Call 9988776655 to claim your lottery prize today"',
            'spam,"Free entry in 2 a wkly comp to win FA Cup final tkts"',
            'spam,"Your bank account is suspended, verify KYC at http://fake-bank.xyz"',
            'spam,"Claim your free iPhone 16 reward now by paying shipping fee"',
            'ham,"Hey, are we still meeting for lunch at 1 PM today?"',
            'ham,"Can you pick up groceries on your way home from work?"',
            'ham,"Happy birthday! Wishing you a wonderful year ahead."',
            'ham,"The team meeting has been moved to Room 302 at 3 PM."',
            'ham,"Your dental appointment is confirmed for Tuesday at 10 AM."',
        ]
        csv_buf = io.StringIO("\n".join(rows))
        kaggle_df = load_dataset(csv_buf)
        self.assertEqual(len(kaggle_df), 10)
        self.assertEqual(set(kaggle_df["label"]), {SUSPICIOUS_LABEL, LEGITIMATE_LABEL})

        kaggle_model = train_model(kaggle_df, dataset_name="spam.csv")
        self.assertGreater(kaggle_model.metrics.accuracy, 0.0)


if __name__ == "__main__":
    unittest.main()
