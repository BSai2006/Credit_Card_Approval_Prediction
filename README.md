# Credit Card Approval Prediction System

This repository contains a complete end-to-end Machine Learning and Web Application project built for the **SmartBridge AI/ML Internship**. The system predicts whether a credit card application should be **Approved** (Low Risk) or **Rejected** (High Risk) based on applicant demographic profiles and historical credit card repayment behaviors.

---

## Project Architecture & Structure

```text
Credit_Card_Approval_Prediction/
│
├── model/                      # Serialized ML assets
│   ├── best_model.pkl          # Trained best model pipeline (joblib)
│   └── metrics.json            # Model performance comparison statistics
│
├── static/                     # Web assets
│   ├── css/
│   │   └── style.css           # Custom UI styling and micro-animations
│   └── images/
│       ├── eda_correlation.png # Heatmap generated during training
│       ├── eda_income.png      # Income distribution generated during training
│       └── eda_target.png      # Class balance pie chart generated during training
│
├── templates/                  # Flask HTML templates
│   ├── base.html               # Shared layout wrapper
│   ├── index.html              # Home page & Model Comparison leaderboard
│   ├── predict.html            # Evaluation form & Predict outcome card
│   └── dashboard.html          # EDA dashboard page
│
├── application_record.csv      # Applicant demographics dataset
├── credit_record.csv           # Client repayment status tracking dataset
├── app.py                      # Flask web application entrypoint
├── train_model.py              # ML pipeline training and comparison script
├── requirements.txt            # Project python dependencies
├── .gitignore                  # Git untracked files specification
└── README.md                   # Project documentation
```

---

## Machine Learning Pipeline

The project implements a complete, structured data science pipeline:
1. **Repayment Label Generation (`credit_record.csv`):**
   Clients are grouped by `ID`. An applicant is classified as a **Bad Client (1 / High Risk)** if they had any month with a status of `1` (30-59 days past due), `2` (60-89 days past due), `3` (90-119 days past due), `4` (120-149 days past due), or `5` (150+ days past due or write-off). Otherwise, they are classified as a **Good Client (0 / Low Risk)**.
2. **Merging & Cleaning:**
   The demographics and payment datasets are merged using an inner join on the client `ID`. Duplicate customer entries are removed, and missing values in `OCCUPATION_TYPE` are filled with `"Unknown"`.
3. **Feature Engineering:**
   - Converts `DAYS_BIRTH` to a positive `Age` (years).
   - Converts `DAYS_EMPLOYED` to positive `Years_Employed` (years), setting pensioner/unemployed values (positive flags) to 0.
   - Extracts a binary `Is_Unemployed` feature (1 if `DAYS_EMPLOYED` was positive, 0 otherwise).
   - Drops redundant columns (`DAYS_BIRTH`, `DAYS_EMPLOYED`, constant column `FLAG_MOBIL`).
4. **Preprocessing Pipeline (`ColumnTransformer`):**
   - **Numerical Features** (`Age`, `Years_Employed`, `AMT_INCOME_TOTAL`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`): Imputed with median and scaled using `StandardScaler`.
   - **Categorical Features** (All other attributes): Imputed with constant values and encoded using `OneHotEncoder(handle_unknown='ignore')`.
5. **Handling Class Imbalance:**
   Class weighting (`class_weight='balanced'` and `scale_pos_weight` for XGBoost) is dynamically calculated on the training split to handle class imbalance (approx. 11.8% Bad / 88.2% Good).
6. **Model Selection:**
   Four classifiers are trained and compared:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost
   
   The pipeline selects the model with the highest **F1-Score** (a robust metric for imbalanced data) and serializes the entire preprocessing + classifier pipeline as a single `joblib` file (`model/best_model.pkl`).

---

## Setup and Installation

### Prerequisites
- Python 3.8+ (tested on Python 3.14.6)
- Git (optional)

### Step 1: Clone or Open Project
Ensure all files are placed in the project directory, and your terminal is positioned there:
```bash
cd Credit_Card_Approval_Prediction
```

### Step 2: Set up Virtual Environment
Create and activate a Python virtual environment to keep dependencies isolated:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Requirements
Install all dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 4: Run Model Training & EDA
Execute `train_model.py` to process the data, generate dashboard charts, and train/compare models:
```bash
python train_model.py
```
Upon successful completion, this script will log performance reports, generate charts inside `static/images/`, and save the best model to `model/best_model.pkl` along with `model/metrics.json`.

### Step 5: Start Flask Web Application
Launch the Flask development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/`.

---

## Web Application Features

1. **Home Page (`/`):**
   - Introduces the project's background and methodology.
   - Features a **Model Performance Leaderboard** showing accuracy, precision, recall, F1, and AUC for all models. The best model is highlighted with a gold star icon.
2. **Prediction Tool (`/predict`):**
   - Responsive multi-column form to input candidate features.
   - Dynamic JavaScript toggles: Disables "Years Employed" if "Unemployed/Retired" is chosen.
   - Displays result card with a bright visual badge ("Approved" in green, "Rejected" in red) and a **Confidence Score** progress bar.
3. **EDA Dashboard (`/dashboard`):**
   - Displays the plots generated during the training phase.
   - Explains the target distribution, income density curves, and feature correlations.
