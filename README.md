# DSE · ACI — LSTM Forecasting

Next-day price forecasting for a Dhaka Stock Exchange stock (ACI Limited) with a
stacked LSTM, evaluated honestly against a naive "tomorrow = today" persistence
baseline (MAPE 1.3%).

**Live demo:** https://huggingface.co/spaces/Radowana/dse-lstm-forecasting

## What's here

- `app.py` — the Gradio app served on Hugging Face Spaces. Loads the trained LSTM
  (`aci_lstm_model.keras`), scaler, and metadata, then renders price history,
  evaluation metrics, an interactive multi-step forecast, and permutation feature
  importance.
- `index.html` — a standalone dark "operator dossier" themed dashboard front-end
  (Chart.js) built against a small FastAPI-style JSON API, kept here for reference.
- `requirements.txt` — Python dependencies for the Gradio app.

Trained model artifacts (`aci_lstm_model.keras`, `scaler.joblib`, `metadata.joblib`,
`aci_clean.joblib`) are hosted alongside the live app on the Hugging Face Space
rather than duplicated here — that's where they're actually loaded from at runtime.

## Methodology

- Chronological train / validation / test split — no shuffling, no leakage.
- Scaler fit on the training split only, then applied to validation/test.
- Evaluated against a naive persistence baseline (predict "no change from
  yesterday"), which is a deceptively strong baseline for daily equity prices
  since they behave close to a random walk. Reporting this comparison honestly —
  rather than hiding it — is the point.
- Permutation importance over input features to sanity-check what the model is
  actually using.

## Tech stack

Python · TensorFlow/Keras · scikit-learn · pandas · Gradio · Hugging Face Spaces

---

Part of [Radowana Shaamim's](https://radioweb.info) ML portfolio.
