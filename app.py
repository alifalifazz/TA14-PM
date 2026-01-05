import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# CONFIG
st.set_page_config(
    page_title="Heart Disease Prediction - XGBoost",
    page_icon="❤️",
    layout="centered"
)

# LOAD DATA
df = pd.read_csv("dataset/heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

# TRAIN MODEL
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

sm = SMOTE(random_state=2)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

model = XGBClassifier(
    learning_rate=0.05,
    max_depth=3,
    n_estimators=50,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=0
)

model.fit(X_train_res, y_train_res)

# UI HEADER
st.title("❤️ Heart Disease Prediction System")
st.write(
    "Aplikasi ini memprediksi risiko penyakit jantung menggunakan "
    "**XGBoost (Ensemble Learning)**."
)

# TABS
tab1, tab2 = st.tabs(["🔍 Prediction", "📊 Model Evaluation"])

# TAB 1 — PREDICTION
with tab1:
    st.subheader("📝 Input Data Pasien")

    with st.form("prediction_form"):
        age = st.number_input("Age", 1, 100, 40)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
        chol = st.number_input("Cholesterol", 100, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.selectbox("Rest ECG Result", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
        oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        slope = st.selectbox("Slope of ST Segment", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", [0, 1, 2, 3])

        submit = st.form_submit_button("🔮 Predict")

    if submit:
        input_data = np.array([[
            age, sex, cp, trestbps, chol, fbs,
            restecg, thalach, exang, oldpeak,
            slope, ca, thal
        ]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("📌 Prediction Result")

        if prediction == 1:
            st.error("⚠️ Terkena Penyakit Jantung")
        else:
            st.success("✅ Tidak Terkena Penyakit Jantung")

        st.metric(
            label="Risiko Penyakit Jantung",
            value=f"{probability*100:.2f}%"
        )

        if probability < 0.3:
            st.info("Risiko rendah. Tetap jaga pola hidup sehat.")
        elif probability < 0.7:
            st.warning("Risiko sedang. Disarankan konsultasi dokter.")
        else:
            st.error("Risiko tinggi. Segera lakukan pemeriksaan medis.")

        st.subheader("📊 Feature Importance")
        st.image(
            "static/Feature Importance.png"
        )

# TAB 2 — MODEL EVALUATION
with tab2:
    st.subheader("🔢 Confusion Matrix")
    st.image(
        "static/Confusion Matrix.png"
    )

    st.subheader("📈 ROC Curve")
    st.image(
        "static/ROC Curve.png"
    )