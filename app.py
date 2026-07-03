import os
import json
import logging
import pandas as pd
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'smartcard_prediction_secret_key_for_internship'

# Global variables for model and metrics
best_model = None
metrics_data = None

def load_model_and_metrics():
    """Load the pre-trained model pipeline and training metrics."""
    global best_model, metrics_data
    model_path = os.path.join('model', 'best_model.pkl')
    metrics_path = os.path.join('model', 'metrics.json')

    # Load metrics
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r') as f:
                metrics_data = json.load(f)
            logger.info("Successfully loaded metrics.json.")
        except Exception as e:
            logger.error(f"Error loading metrics.json: {e}")
    else:
        logger.warning("metrics.json not found. Make sure train_model.py has run successfully.")

    # Load model pipeline
    if os.path.exists(model_path):
        try:
            best_model = joblib.load(model_path)
            logger.info(f"Successfully loaded best model: {model_path}")
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {e}")
    else:
        logger.warning("best_model.pkl not found. Make sure train_model.py has run successfully.")

# Load model and metrics on startup
load_model_and_metrics()

@app.route('/')
def home():
    # Reload metrics in case training was run after server started
    global metrics_data
    metrics_path = os.path.join('model', 'metrics.json')
    if not metrics_data and os.path.exists(metrics_path):
        load_model_and_metrics()
        
    return render_template('index.html', metrics=metrics_data)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global best_model, metrics_data
    
    # Reload model if it wasn't loaded (e.g. trained after server start)
    model_path = os.path.join('model', 'best_model.pkl')
    if not best_model and os.path.exists(model_path):
        load_model_and_metrics()

    # Default empty form data
    form_data = {
        'CODE_GENDER': 'F',
        'Age': '30',
        'NAME_FAMILY_STATUS': 'Married',
        'CNT_CHILDREN': '0',
        'CNT_FAM_MEMBERS': '2',
        'AMT_INCOME_TOTAL': '150000',
        'NAME_INCOME_TYPE': 'Working',
        'NAME_EDUCATION_TYPE': 'Secondary / secondary special',
        'NAME_HOUSING_TYPE': 'House / apartment',
        'Is_Unemployed': '0',
        'Years_Employed': '5.0',
        'OCCUPATION_TYPE': 'Unknown',
        'FLAG_OWN_CAR': 'N',
        'FLAG_OWN_REALTY': 'Y',
        'FLAG_WORK_PHONE': '0',
        'FLAG_PHONE': '0',
        'FLAG_EMAIL': '0'
    }

    prediction = None
    confidence = None
    model_name = None

    if request.method == 'POST':
        if not best_model:
            flash("Prediction failed: Model is not trained yet. Please run 'train_model.py' first.", "danger")
            return render_template('predict.html', prediction=None, confidence=None, form_data=request.form)

        try:
            # Retrieve inputs and bind them to the correct data types
            gender = request.form.get('CODE_GENDER', 'F')
            age = float(request.form.get('Age', 30))
            family_status = request.form.get('NAME_FAMILY_STATUS', 'Married')
            children = int(request.form.get('CNT_CHILDREN', 0))
            fam_members = float(request.form.get('CNT_FAM_MEMBERS', 2))
            income = float(request.form.get('AMT_INCOME_TOTAL', 150000))
            income_type = request.form.get('NAME_INCOME_TYPE', 'Working')
            education = request.form.get('NAME_EDUCATION_TYPE', 'Secondary / secondary special')
            housing = request.form.get('NAME_HOUSING_TYPE', 'House / apartment')
            is_unemployed = int(request.form.get('Is_Unemployed', 0))
            
            # If unemployed, years employed is 0
            if is_unemployed == 1:
                years_employed = 0.0
            else:
                years_employed = float(request.form.get('Years_Employed', 5.0))
                
            occupation = request.form.get('OCCUPATION_TYPE', 'Unknown')
            own_car = request.form.get('FLAG_OWN_CAR', 'N')
            own_realty = request.form.get('FLAG_OWN_REALTY', 'Y')
            work_phone = int(request.form.get('FLAG_WORK_PHONE', 0))
            phone = int(request.form.get('FLAG_PHONE', 0))
            email = int(request.form.get('FLAG_EMAIL', 0))

            # Store in form_data dictionary to display back to form
            form_data = {
                'CODE_GENDER': gender,
                'Age': str(int(age)),
                'NAME_FAMILY_STATUS': family_status,
                'CNT_CHILDREN': str(children),
                'CNT_FAM_MEMBERS': str(int(fam_members)),
                'AMT_INCOME_TOTAL': str(int(income)),
                'NAME_INCOME_TYPE': income_type,
                'NAME_EDUCATION_TYPE': education,
                'NAME_HOUSING_TYPE': housing,
                'Is_Unemployed': str(is_unemployed),
                'Years_Employed': f"{years_employed:.1f}",
                'OCCUPATION_TYPE': occupation,
                'FLAG_OWN_CAR': own_car,
                'FLAG_OWN_REALTY': own_realty,
                'FLAG_WORK_PHONE': str(work_phone),
                'FLAG_PHONE': str(phone),
                'FLAG_EMAIL': str(email)
            }

            # Create Pandas DataFrame matching exactly the expected pipeline input
            input_df = pd.DataFrame({
                'Age': [age],
                'Years_Employed': [years_employed],
                'AMT_INCOME_TOTAL': [income],
                'CNT_CHILDREN': [children],
                'CNT_FAM_MEMBERS': [fam_members],
                'CODE_GENDER': [gender],
                'FLAG_OWN_CAR': [own_car],
                'FLAG_OWN_REALTY': [own_realty],
                'NAME_INCOME_TYPE': [income_type],
                'NAME_EDUCATION_TYPE': [education],
                'NAME_FAMILY_STATUS': [family_status],
                'NAME_HOUSING_TYPE': [housing],
                'OCCUPATION_TYPE': [occupation],
                'FLAG_WORK_PHONE': [work_phone],
                'FLAG_PHONE': [phone],
                'FLAG_EMAIL': [email],
                'Is_Unemployed': [is_unemployed]
            })

            # Predict class (0 = Approved, 1 = Rejected)
            pred_class = int(best_model.predict(input_df)[0])
            
            # Predict probabilities
            probs = best_model.predict_proba(input_df)[0]
            pred_confidence = float(probs[pred_class])

            prediction = pred_class
            confidence = pred_confidence
            model_name = metrics_data.get('best_model_name', 'Trained Classifier') if metrics_data else 'Classifier'
            
            logger.info(f"Prediction: {prediction} (Class 0 = Approved, 1 = Rejected) with confidence: {confidence:.4f}")
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            flash(f"Error processing input: {str(e)}", "danger")

    return render_template(
        'predict.html', 
        prediction=prediction, 
        confidence=confidence, 
        form_data=form_data,
        model_name=model_name
    )

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

if __name__ == '__main__':
    # Bind to all interfaces (0.0.0.0) for potential container/external hosting
    # and use standard Flask port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
