# R.U.P.Y — Real-Estate Unified Prediction Using Python

A machine learning web application that estimates residential property prices across **241 localities in Bengaluru**, built with **Scikit-Learn**, **Flask**, and **Tailwind CSS**.

## Overview

- **Data Cleaning & Feature Engineering:** Processed **13,320** raw listings from the Bengaluru House Price dataset down to **7,329** valid records by standardizing mixed area units (`total_sqft`), extracting numeric BHK counts, grouping rare localities (<= 10 listings) under `"other"`, and filtering out `< 300 sq. ft. per BHK` entries along with price-per-sq.-ft. and BHK outliers.
- **Model Performance:** Trained a Scikit-Learn `LinearRegression` model using one-hot encoded locations, achieving an **R² score of 0.8452 (84.52%)** on test data.
- **Web Interface & API:** Built a lightweight Flask backend (`/api/predict`) with input validation and a clean frontend that outputs estimated prices in ₹ Lakhs alongside price per sq. ft.

## Tech Stack

- **Backend & ML:** Python, Flask, Scikit-Learn, NumPy, Gunicorn
- **Frontend:** HTML, Tailwind CSS, JavaScript

## Project Files

- `app.py` — Flask server, input validation, and `/api/predict` endpoint
- `model/` — Serialized `LinearRegression` model (`.pickle`) and feature metadata (`columns.json`)
- `notebooks/House_Price_Prediction.ipynb` — Exploratory analysis, outlier removal, and model training
- `templates/index.html` — Property estimator interface

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Deeps-04/rupy-real-estate.git](https://github.com/Deeps-04/rupy-real-estate.git)
   cd rupy-real-estate