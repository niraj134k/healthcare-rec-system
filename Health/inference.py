"""
inference.py — Production inference layer for the Personalized Healthcare
& Medicine Recommendation System.

This is the file you deploy: import it in a REST API (FastAPI/Flask),
a batch job, or a notebook, and call the three functions at the bottom.

Required files (paths are relative to this script by default):
    models/effectiveness_classifier.pkl
    models/rating_regressor.pkl
    models/recommender_data.pkl
    models/tfidf_vectorizer.pkl
    models/drug_encoder.pkl
    models/condition_encoder.pkl
    data/tfidf_matrix.npz              <- regenerate via notebook 02 if missing
    data/drug_condition_scores.csv     <- included in the delivered package
"""

import os
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

NUMERIC_FEATURES = [
    'drug_id', 'condition_id', 'usefulCount', 'sentiment_compound', 'sentiment_pos',
    'sentiment_neg', 'sentiment_neu', 'review_char_len', 'review_word_count',
    'avg_rating', 'review_count', 'avg_useful', 'avg_sentiment', 'bayesian_score'
]


class DrugRecommender:
    """Hybrid recommender: Bayesian evidence score + TF-IDF content similarity."""

    def __init__(self, scores_table, tfidf_vectorizer, tfidf_matrix, review_meta):
        self.scores_table = scores_table
        self.tfidf_vectorizer = tfidf_vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.review_meta = review_meta

    def recommend_by_condition(self, condition, top_n=5, min_reviews=5):
        subset = self.scores_table[
            (self.scores_table['condition'].str.lower() == condition.lower()) &
            (self.scores_table['review_count'] >= min_reviews)
        ].sort_values('recommend_score', ascending=False)
        cols = ['drugName', 'condition', 'avg_rating', 'review_count', 'recommend_score']
        return subset[cols].head(top_n).reset_index(drop=True) if not subset.empty else pd.DataFrame(columns=cols)

    def recommend_by_text(self, patient_text, top_n=5, min_reviews=5):
        if self.tfidf_matrix is None:
            raise RuntimeError(
                "tfidf_matrix.npz not loaded — free-text recommendations unavailable. "
                "Re-run notebook 02 to regenerate data/tfidf_matrix.npz, or use recommend_by_condition() instead."
            )
        query_vec = self.tfidf_vectorizer.transform([patient_text])
        sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_idx = sims.argsort()[::-1][:200]

        candidates = self.review_meta.iloc[top_idx].copy()
        candidates['similarity'] = sims[top_idx]

        merged = candidates.merge(
            self.scores_table[['drugName', 'condition', 'avg_rating', 'review_count', 'recommend_score']],
            on=['drugName', 'condition'], how='left'
        )
        merged = merged[merged['review_count'] >= min_reviews]
        merged = merged.drop_duplicates(subset=['drugName', 'condition'])
        merged = merged.sort_values(['similarity', 'recommend_score'], ascending=False)

        cols = ['drugName', 'condition', 'avg_rating', 'review_count', 'recommend_score', 'similarity']
        return merged[cols].head(top_n).reset_index(drop=True)


class HealthcareMLService:
    """Loads every trained artifact once; call methods for predictions/recommendations.

    Usage:
        service = HealthcareMLService()
        service.recommend_by_condition("Depression", top_n=5)
        service.predict_effectiveness(review_text, drug_name, condition)
    """

    def __init__(self, models_dir=MODELS_DIR, data_dir=DATA_DIR):
        self.classifier = joblib.load(os.path.join(models_dir, "effectiveness_classifier.pkl"))
        self.regressor = joblib.load(os.path.join(models_dir, "rating_regressor.pkl"))
        self.tfidf_vectorizer = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.pkl"))
        self.drug_encoder = joblib.load(os.path.join(models_dir, "drug_encoder.pkl"))
        self.condition_encoder = joblib.load(os.path.join(models_dir, "condition_encoder.pkl"))
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

        rec_data = joblib.load(os.path.join(models_dir, "recommender_data.pkl"))
        self.scores_table = rec_data["scores_table"]

        tfidf_matrix_path = os.path.join(data_dir, "tfidf_matrix.npz")
        tfidf_matrix = sp.load_npz(tfidf_matrix_path) if os.path.exists(tfidf_matrix_path) else None

        self.recommender = DrugRecommender(
            scores_table=self.scores_table,
            tfidf_vectorizer=self.tfidf_vectorizer,
            tfidf_matrix=tfidf_matrix,
            review_meta=rec_data["review_meta"],
        )

        self.global_avg_rating = self.scores_table['avg_rating'].mean()
        self.global_avg_useful = self.scores_table['avg_useful'].mean()

    # ---------- Recommendations ----------

    def recommend_by_condition(self, condition, top_n=5):
        """Given a medical condition, return the top_n ranked drug options."""
        return self.recommender.recommend_by_condition(condition, top_n=top_n)

    def recommend_by_text(self, patient_text, top_n=5):
        """Given a free-text symptom/experience description, return ranked drug options."""
        return self.recommender.recommend_by_text(patient_text, top_n=top_n)

    # ---------- Predictions on new/incoming reviews ----------

    def _build_feature_vector(self, review_text, drug_name, condition, useful_count=0):
        sent = self.sentiment_analyzer.polarity_scores(review_text)

        try:
            drug_id = self.drug_encoder.transform([drug_name])[0]
        except ValueError:
            drug_id = -1  # unseen drug at inference time
        try:
            condition_id = self.condition_encoder.transform([condition])[0]
        except ValueError:
            condition_id = -1  # unseen condition at inference time

        hist = self.scores_table[
            (self.scores_table['drugName'] == drug_name) & (self.scores_table['condition'] == condition)
        ]
        avg_rating = hist['avg_rating'].values[0] if len(hist) else self.global_avg_rating
        review_count = hist['review_count'].values[0] if len(hist) else 0
        avg_useful = hist['avg_useful'].values[0] if len(hist) else self.global_avg_useful
        avg_sentiment = hist['avg_sentiment'].values[0] if len(hist) else 0.0
        bayesian_score = hist['bayesian_score'].values[0] if len(hist) else self.global_avg_rating

        numeric_vec = np.array([[
            drug_id, condition_id, useful_count, sent['compound'], sent['pos'], sent['neg'], sent['neu'],
            len(review_text), len(review_text.split()), avg_rating, review_count, avg_useful,
            avg_sentiment, bayesian_score
        ]])
        text_vec = self.tfidf_vectorizer.transform([review_text])
        return sp.hstack([sp.csr_matrix(numeric_vec), text_vec]).tocsr()

    def predict_effectiveness(self, review_text, drug_name, condition, useful_count=0):
        """Returns probability (0-1) that a patient will find this drug effective (rating >= 7)."""
        X = self._build_feature_vector(review_text, drug_name, condition, useful_count)
        proba = self.classifier.predict_proba(X)[0, 1]
        return {
            "drug": drug_name,
            "condition": condition,
            "effective_probability": round(float(proba), 3),
            "predicted_label": "effective" if proba >= 0.5 else "not_effective"
        }

    def predict_rating(self, review_text, drug_name, condition, useful_count=0):
        """Returns the expected numeric satisfaction rating (1-10)."""
        X = self._build_feature_vector(review_text, drug_name, condition, useful_count)
        rating = self.regressor.predict(X)[0]
        return {
            "drug": drug_name,
            "condition": condition,
            "predicted_rating": round(float(rating), 2)
        }


# --------------------------------------------------------------------------
# Example usage (run: python inference.py)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    service = HealthcareMLService()

    print("\n=== Recommend by condition ===")
    print(service.recommend_by_condition("Depression", top_n=5))

    print("\n=== Recommend by free-text symptoms ===")
    try:
        print(service.recommend_by_text("trouble sleeping and constant anxious worry", top_n=5))
    except RuntimeError as e:
        print(e)

    print("\n=== Predict effectiveness of a new incoming review ===")
    review = "This medication completely changed my life. My anxiety is gone and I finally sleep well."
    print(service.predict_effectiveness(review, drug_name="Sertraline", condition="Anxiety"))

    print("\n=== Predict expected rating for a new incoming review ===")
    print(service.predict_rating(review, drug_name="Sertraline", condition="Anxiety"))
