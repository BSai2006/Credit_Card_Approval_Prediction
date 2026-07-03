import os
import json
import logging
import matplotlib
# Use Agg backend for matplotlib to prevent GUI popup freezes in non-interactive environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib

# ML Pipeline imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_directories():
    """Create directory structure for model and static files."""
    os.makedirs('model', exist_ok=True)
    os.makedirs(os.path.join('static', 'images'), exist_ok=True)
    logger.info("Created necessary model and static image directories.")

def load_and_preprocess_data():
    """Load application and credit records, merge them, and clean features."""
    app_path = 'application_record.csv'
    credit_path = 'credit_record.csv'

    if not os.path.exists(app_path) or not os.path.exists(credit_path):
        raise FileNotFoundError(f"Missing dataset files in workspace: {app_path} or {credit_path}")

    logger.info("Loading application_record.csv and credit_record.csv...")
    df_app = pd.read_csv(app_path)
    df_credit = pd.read_csv(credit_path)
    
    logger.info(f"Loaded {df_app.shape[0]} application records and {df_credit.shape[0]} credit status records.")

    # 1. Generating labels from credit record
    # Status explanation:
    # 0: 1-29 days past due
    # 1: 30-59 days past due
    # 2: 60-89 days overdue
    # 3: 90-119 days overdue
    # 4: 120-149 days overdue
    # 5: Overdue or bad debts, write-offs for more than 150 days
    # C: Paid off that month
    # X: No loan for the month
    # Definition of Bad Client (1): Any month with STATUS in ['1', '2', '3', '4', '5'] (overdue by 30+ days)
    # Definition of Good Client (0): Otherwise
    logger.info("Generating target label based on monthly payment status history...")
    bad_statuses = {'1', '2', '3', '4', '5'}
    
    # Group by ID and find if any month has a status in bad_statuses
    df_credit['Is_Bad'] = df_credit['STATUS'].astype(str).isin(bad_statuses).astype(int)
    df_label = df_credit.groupby('ID')['Is_Bad'].max().reset_index()
    df_label.rename(columns={'Is_Bad': 'Target'}, inplace=True)
    
    # 2. Merge datasets using ID column
    logger.info("Merging application and credit datasets...")
    df_merged = pd.merge(df_app, df_label, on='ID', how='inner')
    logger.info(f"Merged dataset contains {df_merged.shape[0]} overlapping records.")

    # 3. Clean & Feature Engineering
    logger.info("Performing feature engineering and data cleaning...")
    
    # Remove duplicate IDs to ensure 1 unique row per client ID
    df_merged = df_merged.drop_duplicates(subset='ID', keep='first')
    logger.info(f"Shape after removing duplicate IDs: {df_merged.shape[0]}")

    # Handle missing values in OCCUPATION_TYPE
    df_merged['OCCUPATION_TYPE'] = df_merged['OCCUPATION_TYPE'].fillna('Unknown')

    # Convert DAYS_BIRTH (negative) to Age in years (positive)
    df_merged['Age'] = -df_merged['DAYS_BIRTH'] / 365.25
    
    # Convert DAYS_EMPLOYED (negative represents working days, positive represents unemployed)
    # Pensioners/unemployed have positive values (usually 365243)
    df_merged['Is_Unemployed'] = (df_merged['DAYS_EMPLOYED'] > 0).astype(int)
    df_merged['Years_Employed'] = df_merged['DAYS_EMPLOYED'].apply(lambda x: -x / 365.25 if x < 0 else 0.0)

    # Drop raw and redundant columns
    cols_to_drop = ['DAYS_BIRTH', 'DAYS_EMPLOYED', 'FLAG_MOBIL']
    df_merged.drop(columns=[col for col in cols_to_drop if col in df_merged.columns], inplace=True)

    logger.info("Feature engineering completed successfully.")
    return df_merged

def generate_eda_charts(df):
    """Generate and save visual EDA charts."""
    logger.info("Generating EDA charts...")
    images_dir = os.path.join('static', 'images')
    
    # Set aesthetics
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.family'] = 'sans-serif'
    
    # 1. Target Variable distribution
    plt.figure(figsize=(7, 6))
    target_counts = df['Target'].value_counts()
    labels = [f"Approved (Good, {target_counts[0]})", f"Rejected (Bad, {target_counts[1]})"]
    colors = ['#4361ee', '#f72585']
    plt.pie(target_counts, labels=labels, autopct='%1.2f%%', startangle=90, colors=colors, 
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}, textprops={'fontsize': 11, 'weight': 'bold'})
    plt.title("Credit Card Approval Distribution (Target)", fontsize=14, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'eda_target.png'), dpi=150)
    plt.close()

    # 2. Income Distribution by Target
    plt.figure(figsize=(9, 6))
    # Filter extreme outliers for better visualization (e.g. 99th percentile)
    income_limit = df['AMT_INCOME_TOTAL'].quantile(0.99)
    df_filtered = df[df['AMT_INCOME_TOTAL'] <= income_limit]
    
    sns.kdeplot(data=df_filtered, x='AMT_INCOME_TOTAL', hue='Target', fill=True, common_norm=False, palette=colors, alpha=0.5, linewidth=2)
    plt.title("Income Distribution by Card Approval Status", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Annual Income ($)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.legend(title="Status", labels=["Rejected (Bad)", "Approved (Good)"])
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'eda_income.png'), dpi=150)
    plt.close()

    # 3. Correlation heatmap of numerical features
    plt.figure(figsize=(8, 6))
    num_cols = ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'Age', 'Years_Employed', 'CNT_FAM_MEMBERS']
    corr = df[num_cols].corr()
    
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, annot_kws={"size": 11, "weight": "bold"})
    plt.title("Correlation Matrix of Numerical Features", fontsize=14, weight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'eda_correlation.png'), dpi=150)
    plt.close()

    logger.info("EDA charts saved successfully in static/images/.")

def build_preprocessing_pipeline():
    """Build the scikit-learn preprocessing ColumnTransformer."""
    numeric_features = ['Age', 'Years_Employed', 'AMT_INCOME_TOTAL', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS']
    
    # Categorical and binary features
    categorical_features = [
        'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 
        'OCCUPATION_TYPE', 'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL', 'Is_Unemployed'
    ]

    # Preprocessors
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor, numeric_features, categorical_features

def main():
    try:
        create_directories()
        df = load_and_preprocess_data()
        generate_eda_charts(df)
        
        preprocessor, num_features, cat_features = build_preprocessing_pipeline()

        # Define Features (X) and Target (y)
        all_features = num_features + cat_features
        X = df[all_features]
        y = df['Target']

        # Splitting data (80% train, 20% test) stratified to maintain class distributions
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Split data into train size: {X_train.shape[0]} and test size: {X_test.shape[0]}")
        
        # Calculate class weights / scale parameter
        pos_count = (y_train == 1).sum()
        neg_count = (y_train == 0).sum()
        scale_pos = neg_count / pos_count
        logger.info(f"Class imbalance statistics: Good = {neg_count}, Bad = {pos_count}. Imbalance scale = {scale_pos:.2f}")

        # Models dict
        models = {
            'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=10, random_state=42),
            'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(scale_pos_weight=scale_pos, eval_metric='logloss', random_state=42)
        }

        comparison_metrics = {}
        best_f1 = -1
        best_model_name = None
        best_pipeline = None

        print("\n" + "="*80)
        print(f"{'MODEL TRAINING & EVALUATION REPORT':^80}")
        print("="*80)

        # Train and evaluate each model
        for name, model in models.items():
            logger.info(f"Training model: {name}...")
            
            # Create a pipeline combining preprocessing and estimator
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', model)
            ])
            
            # Fit model pipeline
            pipeline.fit(X_train, y_train)
            
            # Predict
            y_pred = pipeline.predict(X_test)
            
            # Predict probabilities
            if hasattr(pipeline, "predict_proba"):
                y_prob = pipeline.predict_proba(X_test)[:, 1]
            else:
                y_prob = y_pred
                
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred)
            
            print(f"\nModel: {name}")
            print("-" * 40)
            print(f"Accuracy:  {acc:.4f}")
            print(f"Precision: {prec:.4f}")
            print(f"Recall:    {rec:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            print(f"ROC-AUC:   {auc:.4f}")
            print("\nConfusion Matrix:")
            print(cm)
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, zero_division=0))
            print("-" * 80)
            
            comparison_metrics[name] = {
                'accuracy': float(acc),
                'precision': float(prec),
                'recall': float(rec),
                'f1': float(f1),
                'auc': float(auc)
            }
            
            # Selection metric is F1-Score (balances precision and recall on imbalanced data)
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                best_pipeline = pipeline

        print("\n" + "="*80)
        print(f"BEST MODEL SELECTED: {best_model_name} with F1-Score of {best_f1:.4f}")
        print("="*80)

        # Save metrics comparison JSON
        metrics_payload = {
            'best_model_name': best_model_name,
            'models': comparison_metrics
        }
        with open(os.path.join('model', 'metrics.json'), 'w') as f:
            json.dump(metrics_payload, f, indent=4)
        logger.info("Saved metrics evaluation to model/metrics.json.")

        # Save best model pipeline
        model_output_path = os.path.join('model', 'best_model.pkl')
        joblib.dump(best_pipeline, model_output_path)
        logger.info(f"Saved best model pipeline to {model_output_path}.")
        
    except Exception as e:
        logger.exception(f"An error occurred during model training: {e}")
        raise

if __name__ == '__main__':
    main()
