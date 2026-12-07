# R.U.P.Y — Real-Estate Unified Prediction Using Python

A machine learning web application that predicts residential property prices across **241 localities in Bengaluru, India**, built with **Scikit-Learn**, **Flask**, and **Tailwind CSS**.

## Highlights & Model Performance
- **Dataset:** 13,320 raw listings from the Bengaluru House Price dataset, cleaned down to **7,329** high-signal records.
- **Feature Engineering & Outlier Removal:**
  - Standardized mixed area units (`total_sqft`) and extracted numeric `BHK` values.
  - Grouped 1,052 rare localities ($\le 10$ listings) into an `"other"` category, yielding **241 one-hot encoded locations**.
  - Removed properties with `< 300 sq. ft. per BHK`, filtered $\pm 1\sigma$ price-per-sq.-ft. outliers per locality, and removed BHK pricing anomalies.
- **Model Accuracy:** Trained a `LinearRegression` model achieving an **$R^2$ score of 0.8452 (84.52%)** on test data.
- **Web App:** Lightweight Flask REST API (`/api/predict`) paired with a responsive UI showing estimated property value in ₹ Lakhs and price per sq. ft.

## Project Structure
```text
rupy-real-estate/
├── app.py                                    # Flask server & prediction API
├── requirements.txt                          # Python dependencies
├── model/
│   ├── bangalore_home_prices_model.pickle    # Trained LinearRegression model
│   └── columns.json                          # Feature & locality column metadata
├── notebooks/
│   └── House_Price_Prediction.ipynb          # Data cleaning, EDA & model training
└── templates/
    └── index.html                            # Frontend UI