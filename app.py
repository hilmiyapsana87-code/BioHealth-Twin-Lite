import streamlit as st
import joblib
import numpy as np

if "predicted" not in st.session_state:
    st.session_state.predicted = False
    
# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(
    page_title="BioHealth Twin Lite",
    page_icon="🩺",
    layout="centered"
)

st.markdown("""
<style>
[data-testid="stMetricValue"] {
    font-size: 20px;
}
[data-testid="stMetricLabel"] {
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
model = joblib.load("diabetes_model.pkl")

# ----------------------------------------------------
# SIDEBAR
# ----------------------------------------------------
st.sidebar.title("🩺 BioHealth Twin Lite")

st.sidebar.info("""
AI-powered diabetes prediction

Version 1.0
Random Forest Model
Accuracy: 72%
""")

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Model Info")
st.sidebar.write("Algorithm: Random Forest Classifier")
st.sidebar.write("Trained on: Pima Indians Diabetes Dataset")
st.sidebar.write("Accuracy: 72%")

st.sidebar.markdown("---")
st.sidebar.caption("Developed by Apsana - B.Tech Biotechnology")

# ----------------------------------------------------
# MAIN TITLE
# ----------------------------------------------------
st.title("🩺 BioHealth Twin Lite")
st.markdown("### AI-Based Diabetes Risk Prediction System")
st.markdown("---")

# ----------------------------------------------------
# TOP METRICS ROW
# ----------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Model Accuracy", "72%")
m2.metric("Algorithm", "Random Forest")
m3.metric("Dataset", "Pima Indians")

st.markdown("---")

# ----------------------------------------------------
# INPUT FORM
# ----------------------------------------------------
st.subheader("📝 Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 0)
    glucose = st.number_input("Glucose", 0, 300, 120)
    blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.5)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

st.success("✅ All inputs entered successfully!")

# ----------------------------------------------------
# PATIENT SUMMARY
# ----------------------------------------------------
st.subheader("📋 Patient Summary")

s1, s2, s3 = st.columns(3)
s1.metric("Age", f"{age}")
s2.metric("BMI", f"{bmi}")
s3.metric("Glucose", f"{glucose}")

st.markdown("---")

# ----------------------------------------------------
# PREDICTION
# ----------------------------------------------------
if st.button("Predict"):
    st.session_state.predicted = True

    if st.session_state.predicted:
        sample = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])
        prediction = model.predict(sample)
        probability = model.predict_proba(sample)
        risk = probability[0][1] * 100
        

    st.subheader("📈 Risk Level")
    st.progress(int(risk))
    st.write(f"Risk Score : {risk:.2f}%")

    st.subheader("🎯 Prediction Result")

    if prediction[0] == 1:
        st.error(f"🔴 High Risk ({risk:.2f}%)")

        r1, r2 = st.columns(2)
        r1.metric("Model Accuracy", "72%")
        r2.metric("Disease Risk", f"{risk:.2f}%")
        st.metric("Prediction", "HIGH RISK")

        st.subheader("💡 Health Suggestions")
        st.write("✅ Consult a doctor.")
        st.write("✅ Reduce sugar intake.")
        st.write("✅ Exercise at least 30 minutes daily.")
        st.write("✅ Monitor blood sugar regularly.")
        st.write("✅ Eat a balanced diet.")

    else:
        st.success(f"🟢 Low Risk ({risk:.2f}%)")

        r1, r2 = st.columns(2)
        r1.metric("Model Accuracy", "72%")
        r2.metric("Disease Risk", f"{risk:.2f}%")
        st.metric("Prediction", "LOW RISK")

    st.subheader("💡 Health Suggestions")
    st.write("✅ Continue a healthy diet.")
    st.write("✅ Exercise regularly.")
    st.write("✅ Maintain a healthy weight.")
    st.write("✅ Drink plenty of water.")
    st.write("✅ Check blood sugar every 6-12 months.")

    st.snow()

    st.markdown("---")

    # ---------------------------------------------
    # WHAT IF SIMULATOR
    # ---------------------------------------------
    st.markdown("---")
    st.subheader("🎮 What If Simulator")
    st.write("Try adjusting the values below to see how your risk changes in real time!")

    sim_col1, sim_col2 = st.columns(2)

    with sim_col1:
        sim_glucose = st.slider("Simulated Glucose", 50, 300, int(glucose))
        sim_bmi = st.slider("Simulated BMI", 10.0, 70.0, float(bmi))

    with sim_col2:
        sim_age = st.slider("Simulated Age", 1, 120, int(age))
        sim_insulin = st.slider("Simulated Insulin", 0, 900, int(insulin))

    sim_sample = np.array([[pregnancies, sim_glucose, blood_pressure,
                             skin_thickness, sim_insulin, sim_bmi, dpf, sim_age]])

    sim_probability = model.predict_proba(sim_sample)
    sim_risk = sim_probability[0][1] * 100

    st.write(f"Simulated Risk Score: {sim_risk:.2f}%")
    st.progress(int(sim_risk))

    diff = sim_risk - risk
    if diff > 0:
        st.warning(f"⚠️ Risk increased by {diff:.2f}% compared to your original result.")
    elif diff < 0:
        st.success(f"✅ Risk decreased by {abs(diff):.2f}% compared to your original result.")
    else:
        st.info("No change in risk.")

# ----------------------------------------------------
# ABOUT SECTION
# ----------------------------------------------------
st.header("ℹ️ About")

st.write("""
BioHealth Twin Lite is an AI-powered healthcare application
that predicts diabetes risk using Machine Learning
(Random Forest Classifier).

Developed by:
Apsana
B.Tech Biotechnology
""")