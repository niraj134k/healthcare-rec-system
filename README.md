# Personalized Healthcare & Medicine Recommendation System

End-to-end ML project built from the Drugs.com patient review dataset.

## Folder structure

```
notebooks/
  01_data_loading_cleaning.ipynb      # load raw data, find & fix anomalies, save cleaned dataset
  02_eda_feature_engineering.ipynb    # deep EDA + sentiment/text/aggregate feature engineering
  03_model_training.ipynb             # train + save effectiveness classifier, rating regressor, recommender
charts/                               # all EDA/model evaluation PNGs exported by the notebooks
models/                               # trained, production-ready model artifacts (see below)
data/
  drug_condition_scores.csv           # the core recommender lookup table (drug x condition -> score)
```

## How to re-run end to end

1. Place `drugsComTrain_raw.csv` and `drugsComTest_raw.csv` in a `data/` folder next to `notebooks/`.
2. Run notebooks **in order** — each one reads what the previous one saved:
   - `01_data_loading_cleaning.ipynb` → writes `data/drugs_cleaned.csv`
   - `02_eda_feature_engineering.ipynb` → writes `data/features_for_modeling.csv`, `data/tfidf_matrix.npz`, and encoder/vectorizer `.pkl` files into `models/`
   - `03_model_training.ipynb` → trains and writes the final model artifacts into `models/`

   Note: intermediate large files (`drugs_cleaned.csv` ~103MB, `features_for_modeling.csv` ~38MB, `tfidf_matrix.npz` ~65MB) are **not included** in this package to keep it lightweight — they are regenerated automatically when you run notebooks 01 and 02.

## Model artifacts (in `models/`)

| File | What it is |
|---|---|
| `effectiveness_classifier.pkl` | LightGBM classifier — predicts if a patient will find a drug effective (rating ≥ 7). Test accuracy 0.837, ROC-AUC 0.909 |
| `rating_regressor.pkl` | LightGBM regressor — predicts expected 1–10 satisfaction rating. Test MAE 1.71, R² 0.536 |
| `recommender_data.pkl` + `tfidf_vectorizer.pkl` | The hybrid recommendation engine — rank drugs by condition or free-text symptom description |
| `drug_encoder.pkl`, `condition_encoder.pkl` | Categorical encoders — must be reused at inference time for consistent IDs |
| `model_registry.json` | Deployment metadata: model types, metrics, expected feature columns |

## Using the recommender in production code

```python
import joblib, scipy.sparse as sp

# Reconstruct the recommender (see notebook 03, section 6, for the DrugRecommender class definition)
data = joblib.load('models/recommender_data.pkl')
tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
tfidf_matrix = sp.load_npz('data/tfidf_matrix.npz')

recommender = DrugRecommender(data['scores_table'], tfidf_vectorizer, tfidf_matrix, data['review_meta'])
recommender.recommend_by_condition('Depression', top_n=5)
recommender.recommend_by_text('trouble sleeping and constant worry', top_n=5)
```

## Important limitation

This is a **decision-support / discovery tool**, not a diagnostic or prescribing engine. The dataset has no dosage, drug-interaction, contraindication, or demographic data. Any production deployment must present recommendations as "what similar patients found effective," paired with a licensed-clinician review step and clear medical disclaimers.
