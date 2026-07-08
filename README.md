# 🍷 Wine Quality Predictor

A simple Streamlit web app that predicts wine quality (on a 0–10 scale) from its chemical properties, using a trained scikit-learn pipeline.

## Features

- Interactive input form for 11 standard wine chemistry measurements (acidity, sugar, sulfur dioxide, pH, alcohol, etc.)
- Helpful tooltips explaining what each property means
- Color-coded prediction result with a plain-English quality label (Excellent / Good / Average / Below Average)
- Expandable section showing your inputs compared to typical dataset values, plus a bar chart

## Requirements

- Python 3.8+
- A trained model file named `wine_quality_pipeline.pkl` in the same directory as the app (a scikit-learn `Pipeline` bundling any preprocessing/scaling with the regression model)

### Python packages

```
streamlit
pandas
joblib
scikit-learn
```

Install them with:

```bash
pip install streamlit pandas joblib scikit-learn
```

## Setup

1. Clone or download this repository.
2. Make sure `wine_quality_pipeline.pkl` is placed in the same folder as the app file.
3. Install the dependencies listed above.

## Running the app

From the project folder, run:

```bash
streamlit run wine_quality_app.py
```

> Replace `wine_quality_app.py` with whatever you've named the app file locally. The filename you pass to `streamlit run` must exactly match the file on disk, and you must run the command from the folder that contains it (or provide the full path).

Streamlit will open the app in your default browser, typically at `http://localhost:8501`.

## Usage

1. Enter the wine's chemical properties in the two input panels (Acidity & Sugar / Composition & Structure).
2. Click **Predict Quality**.
3. View the predicted score, quality label, and — optionally — expand the details section to compare your inputs against typical values.

## Model

The app expects `wine_quality_pipeline.pkl` to be a fitted scikit-learn pipeline that:

- Accepts a DataFrame with these 11 columns (in any order): `fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`
- Returns a numeric quality prediction via `.predict()`

If you retrain the model, just overwrite the `.pkl` file — no app code changes needed as long as the column names stay the same.

## Disclaimer

This app is built for educational purposes and should not be used as a substitute for professional wine evaluation.
