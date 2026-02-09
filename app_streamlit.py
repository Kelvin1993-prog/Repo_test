
# Cardiovascular Risk Assessment System - Streamlit Web App
# Run with: streamlit run app_streamlit.py

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Cardiovascular Risk Assessment",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------------------------------------------------------
# Custom CSS
# -----------------------------------------------------------------------------
st.markdown(
    '''
    <style>
        .main-header {
            font-size: 3rem;
            color: #e74c3c;
            text-align: center;
            font-weight: bold;
        }
        .risk-high {
            background-color: #f8d7da;
            color: #721c24;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: bold;
        }
        .risk-medium {
            background-color: #fff3cd;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: bold;
        }
        .risk-low {
            background-color: #d4edda;
            color: #155724;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: bold;
        }
    </style>
    ''',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Load models
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    try:
        with open('lightgbm_risk_predictor.pkl', 'rb') as f:
            lightgbm_model = pickle.load(f)

        with open('logreg_screening_recommender.pkl', 'rb') as f:
            logreg_model = pickle.load(f)

        with open('feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)

        return lightgbm_model, logreg_model, scaler, feature_names

    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found: {e}")
        st.info("Please ensure all .pkl files are in the same directory as this script.")
        st.stop()


lightgbm_model, logreg_model, scaler, feature_names = load_models()

# -----------------------------------------------------------------------------
# Prediction functions
# -----------------------------------------------------------------------------
def preprocess_input(patient_data):
    df = pd.DataFrame([patient_data])
    df = df[feature_names]
    X_scaled = scaler.transform(df)
    return X_scaled


def predict_risk(patient_data):
    X_scaled = preprocess_input(patient_data)
    risk_prob = lightgbm_model.predict_proba(X_scaled)[0, 1]

    if risk_prob < 0.3:
        category = "Low Risk"
        color = "low"
    elif risk_prob < 0.6:
        category = "Medium Risk"
        color = "medium"
    else:
        category = "High Risk"
        color = "high"

    return {
        'probability': float(risk_prob),
        'percentage': float(risk_prob * 100),
        'category': category,
        'color': color
    }


def identify_risk_factors(patient_data):
    X_scaled = preprocess_input(patient_data)
    coefficients = logreg_model.coef_[0]
    patient_values = X_scaled[0]
    contributions = coefficients * patient_values

    risk_df = pd.DataFrame({
        'Feature': feature_names,
        'Contribution': contributions
    })

    risk_df['Abs_Contribution'] = np.abs(risk_df['Contribution'])
    risk_df = risk_df.sort_values('Abs_Contribution', ascending=False)

    recommendations = []
    for _, row in risk_df.head(5).iterrows():
        if row['Contribution'] > 0:
            feature = row['Feature']
            if 'HighBP' in feature or 'MajorCV' in feature:
                recommendations.append("🩺 Blood Pressure Monitoring")
            elif 'Chol' in feature:
                recommendations.append("💉 Lipid Panel Test")
            elif 'BMI' in feature:
                recommendations.append("⚖️ Weight Management")
            elif 'Diabetes' in feature:
                recommendations.append("🩸 Diabetes Screening")
            elif 'Age' in feature:
                recommendations.append("📋 Age-Appropriate Screening")
            elif 'Smok' in feature:
                recommendations.append("🚭 Smoking Cessation Program")
            elif 'GenHlth' in feature or 'Unhealthy' in feature:
                recommendations.append("🏥 Comprehensive Health Assessment")
            elif 'PhysActivity' in feature:
                recommendations.append("🏃 Exercise Program")

    return {
        'top_factors': risk_df.head(10),
        'recommendations': list(set(recommendations)) if recommendations else ["✅ Continue healthy lifestyle!"]
    }

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="main-header">❤️ Cardiovascular Risk Assessment</div>',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Display model info
# -----------------------------------------------------------------------------
with st.sidebar.expander("ℹ️ Model Features Used"):
    st.write(f"**Engineered Features:** {len(feature_names)}")
    for i, feat in enumerate(feature_names, 1):
        st.write(f"{i}. {feat}")

st.sidebar.markdown("---")

# -----------------------------------------------------------------------------
# Sidebar inputs - Base features to calculate engineered features
# -----------------------------------------------------------------------------
st.sidebar.header("📋 Patient Information")

# Demographics
st.sidebar.markdown("### Demographics")
age = st.sidebar.select_slider(
    "Age Group", 
    list(range(1, 14)), 
    value=7,
    format_func=lambda x: ["18-24", "25-29", "30-34", "35-39", "40-44", 
                           "45-49", "50-54", "55-59", "60-64", "65-69", 
                           "70-74", "75-79", "80+"][x-1]
)
sex = st.sidebar.selectbox("Sex", ["Female", "Male"])
bmi = st.sidebar.number_input("BMI (Body Mass Index)", 10.0, 60.0, 25.0, 0.1)

# Medical Conditions
st.sidebar.markdown("### Medical Conditions")
high_bp = st.sidebar.checkbox("High Blood Pressure")
high_chol = st.sidebar.checkbox("High Cholesterol")
diabetes = st.sidebar.checkbox("Diabetes")
smoker = st.sidebar.checkbox("Smoker")
stroke = st.sidebar.checkbox("Previous Stroke")

# Lifestyle
st.sidebar.markdown("### Lifestyle & Activity")
phys_activity = st.sidebar.checkbox("Physical Activity (last 30 days)")

# Health Status
st.sidebar.markdown("### Health Status")
gen_health_map = {"Excellent": 1, "Very Good": 2, "Good": 3, "Fair": 4, "Poor": 5}
gen_health_label = st.sidebar.select_slider(
    "General Health",
    options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
    value="Good"
)
gen_health = gen_health_map[gen_health_label]

phys_health_days = st.sidebar.slider("Days of Poor Physical Health (last 30 days)", 0, 30, 0)
mental_health_days = st.sidebar.slider("Days of Poor Mental Health (last 30 days)", 0, 30, 0)

# -----------------------------------------------------------------------------
# Calculate engineered features from base inputs
# -----------------------------------------------------------------------------

# Convert inputs to numeric
age_val = float(age)
bmi_val = float(bmi)
sex_val = 1.0 if sex == "Male" else 0.0
high_bp_val = 1.0 if high_bp else 0.0
high_chol_val = 1.0 if high_chol else 0.0
diabetes_val = 1.0 if diabetes else 0.0
smoker_val = 1.0 if smoker else 0.0
stroke_val = 1.0 if stroke else 0.0
phys_activity_val = 1.0 if phys_activity else 0.0

# Build patient data with engineered features matching your model
patient_data = {
    'GenHlth': float(gen_health),
    'Age_HighChol_Interaction': age_val * high_chol_val,
    'Sex_BMI_Interaction': sex_val * bmi_val,
    'Age_BMI_Interaction': age_val * bmi_val,
    'TotalUnhealthyDays': float(phys_health_days + mental_health_days),
    'MajorCVRiskFactors': float(high_bp_val + high_chol_val + diabetes_val + smoker_val + stroke_val),
    'PhysHlth': float(phys_health_days),
    'BMI_PhysActivity_Interaction': bmi_val * phys_activity_val,
    'BMI_HighBP_Interaction': bmi_val * high_bp_val
}

# -----------------------------------------------------------------------------
# Risk assessment
# -----------------------------------------------------------------------------
if st.button("🔍 Assess Risk", type="primary", use_container_width=True):

    risk_result = predict_risk(patient_data)
    risk_factors = identify_risk_factors(patient_data)

    st.markdown("## Results")

    col1, col2, col3 = st.columns(3)

    with col2:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk_result['percentage'],
                title={'text': "Risk Probability"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'steps': [
                        {'range': [0, 30], 'color': "#d4edda"},
                        {'range': [30, 60], 'color': "#fff3cd"},
                        {'range': [60, 100], 'color': "#f8d7da"}
                    ]
                }
            )
        )
        st.plotly_chart(fig, use_container_width=True)

        if risk_result['color'] == 'high':
            st.markdown(
                f'<div class="risk-high">{risk_result["category"]}</div>',
                unsafe_allow_html=True
            )
        elif risk_result['color'] == 'medium':
            st.markdown(
                f'<div class="risk-medium">{risk_result["category"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="risk-low">{risk_result["category"]}</div>',
                unsafe_allow_html=True
            )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Top Risk Factors")
        st.dataframe(
            risk_factors['top_factors'][['Feature', 'Contribution']].head(5),
            use_container_width=True
        )

    with col2:
        st.subheader("🏥 Recommendations")
        for rec in risk_factors['recommendations']:
            st.info(rec)

st.sidebar.markdown("---")
st.sidebar.caption("MSc Data Science Thesis Project")
