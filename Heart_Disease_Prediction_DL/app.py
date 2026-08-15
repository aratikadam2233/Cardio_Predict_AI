import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CardioPredict AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* =========================================================
   GLOBAL
   ========================================================= */

.stApp {
    background:
        linear-gradient(
            135deg,
            #f8fbff 0%,
            #eef5ff 50%,
            #f8fbff 100%
        );
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}


/* =========================================================
   SIDEBAR
   ========================================================= */

section[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            #0b1f3a 0%,
            #123b63 55%,
            #0b2745 100%
        );
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.sidebar-title {
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
}

.sidebar-subtitle {
    font-size: 14px;
    color: #c8d8e8 !important;
    line-height: 1.5;
}

.sidebar-card {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 15px;
    padding: 16px;
    margin: 15px 0;
}


/* =========================================================
   HERO
   ========================================================= */

.hero {
    background:
        linear-gradient(
            120deg,
            #0b1f3a,
            #1261a0,
            #0ea5a8
        );

    padding: 35px 40px;
    border-radius: 24px;
    margin-bottom: 30px;

    box-shadow:
        0 15px 40px rgba(16, 67, 112, 0.18);

    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "❤";
    position: absolute;
    right: 50px;
    top: 5px;
    font-size: 150px;
    opacity: 0.08;
}

.hero-title {
    color: white;
    font-size: 42px;
    font-weight: 850;
    margin: 0;
}

.hero-subtitle {
    color: #d9f4ff;
    font-size: 17px;
    margin-top: 8px;
}

.hero-badge {
    display: inline-block;
    margin-top: 18px;
    padding: 7px 15px;
    border-radius: 50px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    color: white;
    font-size: 13px;
}


/* =========================================================
   SECTION TITLE
   ========================================================= */

.section-header {
    display: flex;
    align-items: center;
    gap: 12px;

    font-size: 25px;
    font-weight: 800;
    color: #102a43;

    margin-top: 25px;
    margin-bottom: 17px;
}

.section-line {
    height: 4px;
    width: 45px;
    border-radius: 20px;
    background: linear-gradient(
        90deg,
        #0ea5a8,
        #1261a0
    );
}


/* =========================================================
   INPUT CARDS
   ========================================================= */

.input-card {
    background: rgba(255,255,255,0.92);
    border: 1px solid #dbe7f2;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 18px;

    box-shadow:
        0 6px 20px rgba(30,70,100,0.06);
}


/* =========================================================
   STREAMLIT INPUTS
   ========================================================= */

label {
    color: #243b53 !important;
    font-weight: 650 !important;
}

div[data-baseweb="select"] > div {
    border-radius: 10px;
}

input {
    border-radius: 10px !important;
}


/* =========================================================
   PREDICT BUTTON
   ========================================================= */

.stButton > button {
    width: 100%;

    height: 60px;

    border-radius: 15px;

    background:
        linear-gradient(
            90deg,
            #0b6e99,
            #0ea5a8
        );

    color: white;

    border: none;

    font-size: 19px;

    font-weight: 800;

    box-shadow:
        0 8px 20px rgba(14,165,168,0.25);

    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);

    box-shadow:
        0 12px 25px rgba(14,165,168,0.35);

    color: white;
}


/* =========================================================
   RESULT CARDS
   ========================================================= */

.result-success {
    background:
        linear-gradient(
            135deg,
            #ecfdf5,
            #d1fae5
        );

    border: 1px solid #86efac;

    border-left: 7px solid #10b981;

    border-radius: 20px;

    padding: 28px;

    margin-top: 20px;

    box-shadow:
        0 10px 25px rgba(16,185,129,0.10);
}

.result-danger {
    background:
        linear-gradient(
            135deg,
            #fff1f2,
            #ffe4e6
        );

    border: 1px solid #fda4af;

    border-left: 7px solid #ef4444;

    border-radius: 20px;

    padding: 28px;

    margin-top: 20px;

    box-shadow:
        0 10px 25px rgba(239,68,68,0.10);
}

.result-title {
    font-size: 32px;
    font-weight: 850;
}

.result-description {
    font-size: 17px;
    margin-top: 8px;
}


/* =========================================================
   METRIC CARDS
   ========================================================= */

[data-testid="stMetric"] {

    background: white !important;

    border: 1px solid #dbe7f2 !important;

    border-radius: 18px !important;

    padding: 20px !important;

    box-shadow:
        0 6px 18px rgba(30,70,100,0.06);
}

[data-testid="stMetricLabel"] {
    color: #486581 !important;
    font-weight: 650 !important;
}

[data-testid="stMetricValue"] {
    color: #102a43 !important;
    font-weight: 850 !important;
}


/* =========================================================
   INFO BOX
   ========================================================= */

.info-card {
    background: #eaf6ff;

    border: 1px solid #b6dcf5;

    border-radius: 16px;

    padding: 18px;

    color: #174a6b;

    margin-top: 20px;
}


/* =========================================================
   FOOTER
   ========================================================= */

.footer {
    text-align: center;

    color: #627d98;

    font-size: 13px;

    margin-top: 45px;

    padding: 20px;

    border-top: 1px solid #dbe7f2;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL FILES
# ============================================================

MODEL_FILE = "heart_disease_ann.keras"
SCALER_FILE = "heart_scaler.pkl"
FEATURE_FILE = "heart_feature_columns.pkl"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_FILE)


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_FILE)


@st.cache_resource
def load_features():
    return joblib.load(FEATURE_FILE)


# ============================================================
# LOAD FILES
# ============================================================

try:

    model = load_model()
    scaler = load_scaler()
    feature_columns = load_features()

except Exception as e:

    st.error("⚠️ Model files could not be loaded.")

    st.code(str(e))

    st.info(
        f"""
Make sure these files are inside the same folder as app.py:

• {MODEL_FILE}
• {SCALER_FILE}
• {FEATURE_FILE}
"""
    )

    st.stop()


# ============================================================
# HERO
# ============================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
🫀 CardioPredict AI
</div>

<div class="hero-subtitle">
Intelligent Heart Disease Risk Prediction using Artificial Neural Networks
</div>

<div class="hero-badge">
🤖 TensorFlow • 🧠 Artificial Neural Network • 📊 Machine Learning
</div>

</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">🫀 CardioPredict</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'AI-powered cardiovascular risk assessment dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("""
    <div class="sidebar-card">

    <b>🤖 Model</b><br>
    Artificial Neural Network

    <br><br>

    <b>⚙️ Framework</b><br>
    TensorFlow / Keras

    <br><br>

    <b>📏 Preprocessing</b><br>
    StandardScaler

    <br><br>

    <b>🔢 Features</b><br>
    Model-trained feature set

    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">

    <b>How it works</b>

    <br><br>

    ① Enter patient information

    <br><br>

    ② Click Predict

    <br><br>

    ③ AI processes the data

    <br><br>

    ④ View probability and risk

    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "For educational and research purposes only. "
        "This tool is not a medical diagnosis."
    )


# ============================================================
# PATIENT INFORMATION
# ============================================================

st.markdown("""
<div class="section-header">
👤 Patient Information
</div>
<div class="section-line"></div>
""", unsafe_allow_html=True)


# ============================================================
# BASIC INFORMATION
# ============================================================

c1, c2, c3 = st.columns(3)

with c1:

    st.markdown("### 👤 Personal Details")

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=50
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )


with c2:

    st.markdown("### 🩺 Blood Pressure")

    systolic_bp = st.number_input(
        "Systolic Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    diastolic_bp = st.number_input(
        "Diastolic Blood Pressure",
        min_value=30,
        max_value=150,
        value=80
    )


with c3:

    st.markdown("### 🧪 Blood Tests")

    cholesterol = st.number_input(
        "Cholesterol",
        min_value=50,
        max_value=500,
        value=200
    )

    glucose = st.number_input(
        "Glucose",
        min_value=40,
        max_value=400,
        value=100
    )


# ============================================================
# CLINICAL INFORMATION
# ============================================================

st.markdown("""
<div class="section-header">
🩺 Clinical Information
</div>
""", unsafe_allow_html=True)


c1, c2, c3 = st.columns(3)


with c1:

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=70.0,
        value=25.0,
        step=0.1
    )

    heart_rate = st.number_input(
        "Heart Rate",
        min_value=30,
        max_value=250,
        value=75
    )


with c2:

    chest_pain_type = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ]
    )

    smoker_status = st.selectbox(
        "Smoking Status",
        [
            "Never",
            "Former",
            "Current"
        ]
    )


with c3:

    family_history = st.selectbox(
        "Family History",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )

    exercise_induced_angina = st.selectbox(
        "Exercise Induced Angina",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )


# ============================================================
# LIFESTYLE
# ============================================================

st.markdown("""
<div class="section-header">
🏃 Lifestyle & Wellness
</div>
""", unsafe_allow_html=True)


c1, c2, c3 = st.columns(3)


with c1:

    daily_steps = st.number_input(
        "Daily Steps",
        min_value=0,
        max_value=50000,
        value=7000,
        step=100
    )


with c2:

    exercise_minutes = st.number_input(
        "Exercise Minutes / Day",
        min_value=0,
        max_value=500,
        value=30,
        step=5
    )


with c3:

    stress_score = st.slider(
        "Stress Score",
        0,
        100,
        50
    )


# ============================================================
# HEALTH CONDITIONS
# ============================================================

st.markdown("""
<div class="section-header">
🧬 Health Conditions
</div>
""", unsafe_allow_html=True)


c1, c2, c3 = st.columns(3)


with c1:

    diabetes = st.selectbox(
        "Diabetes",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )


with c2:

    hypertension = st.selectbox(
        "Hypertension",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )


with c3:

    wearable_owner = st.selectbox(
        "Wearable Device",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )


# ============================================================
# PREDICT
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

predict = st.button(
    "🔍  ANALYZE HEART DISEASE RISK"
)


# ============================================================
# PREDICTION
# ============================================================

if predict:

    try:

        # ----------------------------------------------------
        # CREATE RAW INPUT
        # ----------------------------------------------------

        data = pd.DataFrame({

            "age": [age],

            "sex": [sex],

            "bmi": [bmi],

            "systolic_bp": [systolic_bp],

            "diastolic_bp": [diastolic_bp],

            "cholesterol": [cholesterol],

            "chest_pain_type": [
                chest_pain_type
            ],

            "smoker_status": [
                smoker_status
            ],

            "exercise_induced_angina": [
                exercise_induced_angina
            ],

            "family_history": [
                family_history
            ],

            "wearable_owner": [
                wearable_owner
            ],

            "heart_rate": [
                heart_rate
            ],

            "daily_steps": [
                daily_steps
            ],

            "exercise_minutes": [
                exercise_minutes
            ],

            "stress_score": [
                stress_score
            ],

            "glucose": [
                glucose
            ],

            "diabetes": [
                diabetes
            ],

            "hypertension": [
                hypertension
            ]
        })


        # ----------------------------------------------------
        # ENCODE
        # ----------------------------------------------------

        encoded = pd.get_dummies(
            data,
            columns=[
                "sex",
                "chest_pain_type",
                "smoker_status"
            ],
            dtype=int
        )


        # ----------------------------------------------------
        # ALIGN FEATURES
        # ----------------------------------------------------

        encoded = encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )


        # ----------------------------------------------------
        # SCALE
        # ----------------------------------------------------

        scaled = scaler.transform(encoded)


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        prediction = model.predict(
            scaled,
            verbose=0
        )


        probability = float(
            np.asarray(prediction).flatten()[0]
        )

        probability = np.clip(
            probability,
            0,
            1
        )


        disease_probability = probability

        no_disease_probability = (
            1 - probability
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        if probability >= 0.5:

            result = "Heart Disease Detected"

            result_class = "result-danger"

            icon = "🔴"

            description = (
                "The model estimates a higher probability "
                "of heart disease."
            )

        else:

            result = "No Heart Disease Predicted"

            result_class = "result-success"

            icon = "🟢"

            description = (
                "The model estimates a lower probability "
                "of heart disease."
            )


        # ====================================================
        # RESULT HEADER
        # ====================================================

        st.markdown("""
        <div class="section-header">
        📊 Prediction Result
        </div>
        """, unsafe_allow_html=True)


        # ====================================================
        # RESULT CARD
        # ====================================================

        if probability >= 0.5:

            st.markdown(
                f"""
<div class="result-danger">

<div class="result-title" style="color:#991b1b;">
{icon} {result}
</div>

<div class="result-description" style="color:#7f1d1d;">
{description}
</div>

</div>
""",
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
<div class="result-success">

<div class="result-title" style="color:#065f46;">
{icon} {result}
</div>

<div class="result-description" style="color:#064e3b;">
{description}
</div>

</div>
""",
                unsafe_allow_html=True
            )


        # ====================================================
        # METRICS
        # ====================================================

        st.markdown("<br>", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)


        with m1:

            st.metric(
                "Prediction",
                "Positive"
                if probability >= 0.5
                else "Negative"
            )


        with m2:

            st.metric(
                "Disease Risk",
                f"{disease_probability * 100:.1f}%"
            )


        with m3:

            st.metric(
                "No Disease",
                f"{no_disease_probability * 100:.1f}%"
            )


        with m4:

            confidence = max(
                disease_probability,
                no_disease_probability
            )

            st.metric(
                "Confidence",
                f"{confidence * 100:.1f}%"
            )


        # ====================================================
        # CHARTS
        # ====================================================

        st.markdown("""
        <div class="section-header">
        📈 Risk Visualization
        </div>
        """, unsafe_allow_html=True)


        chart1, chart2 = st.columns(2)


        # ----------------------------------------------------
        # DONUT
        # ----------------------------------------------------

        with chart1:

            fig = go.Figure(
                go.Pie(
                    labels=[
                        "No Heart Disease",
                        "Heart Disease"
                    ],

                    values=[
                        no_disease_probability * 100,
                        disease_probability * 100
                    ],

                    hole=0.68,

                    textinfo="percent",

                    hovertemplate=
                    "%{label}<br>"
                    "%{value:.2f}%<extra></extra>"
                )
            )


            fig.update_layout(

                title={
                    "text":
                    "Heart Disease Probability",
                    "x": 0.5
                },

                height=430,

                margin=dict(
                    l=20,
                    r=20,
                    t=70,
                    b=20
                ),

                showlegend=True
            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


        # ----------------------------------------------------
        # BAR
        # ----------------------------------------------------

        with chart2:

            fig2 = go.Figure()


            fig2.add_trace(
                go.Bar(

                    x=[
                        "No Disease",
                        "Heart Disease"
                    ],

                    y=[
                        no_disease_probability * 100,
                        disease_probability * 100
                    ],

                    text=[
                        f"{no_disease_probability * 100:.1f}%",
                        f"{disease_probability * 100:.1f}%"
                    ],

                    textposition="auto",

                    hovertemplate=
                    "%{x}<br>"
                    "Probability: %{y:.2f}%"
                    "<extra></extra>"
                )
            )


            fig2.update_layout(

                title={
                    "text":
                    "Risk Comparison",
                    "x": 0.5
                },

                yaxis_title="Probability (%)",

                yaxis=dict(
                    range=[0, 100]
                ),

                height=430,

                margin=dict(
                    l=40,
                    r=20,
                    t=70,
                    b=40
                )
            )


            st.plotly_chart(
                fig2,
                use_container_width=True
            )


        # ====================================================
        # RISK GAUGE
        # ====================================================

        st.markdown("""
        <div class="section-header">
        🎯 Risk Gauge
        </div>
        """, unsafe_allow_html=True)


        gauge = go.Figure(
            go.Indicator(

                mode="gauge+number",

                value=disease_probability * 100,

                number={
                    "suffix": "%"
                },

                title={
                    "text":
                    "Heart Disease Risk"
                },

                gauge={

                    "axis": {
                        "range": [0, 100]
                    },

                    "bar": {
                        "color": "#1261a0"
                    },

                    "steps": [

                        {
                            "range": [0, 30],
                            "color": "#d1fae5"
                        },

                        {
                            "range": [30, 60],
                            "color": "#fef3c7"
                        },

                        {
                            "range": [60, 100],
                            "color": "#fee2e2"
                        }
                    ]
                }
            )
        )


        gauge.update_layout(
            height=350,
            margin=dict(
                l=40,
                r=40,
                t=70,
                b=20
            )
        )


        st.plotly_chart(
            gauge,
            use_container_width=True
        )


        # ====================================================
        # PATIENT SUMMARY
        # ====================================================

        st.markdown("""
        <div class="section-header">
        📋 Patient Summary
        </div>
        """, unsafe_allow_html=True)


        summary = pd.DataFrame({

            "Parameter": [

                "Age",
                "Sex",
                "BMI",
                "Systolic BP",
                "Diastolic BP",
                "Cholesterol",
                "Glucose",
                "Heart Rate",
                "Chest Pain",
                "Smoking",
                "Exercise Angina",
                "Family History",
                "Daily Steps",
                "Exercise Minutes",
                "Stress Score",
                "Diabetes",
                "Hypertension",
                "Wearable Device"

            ],

            "Value": [

                age,
                sex,
                bmi,
                systolic_bp,
                diastolic_bp,
                cholesterol,
                glucose,
                heart_rate,
                chest_pain_type,
                smoker_status,

                "Yes"
                if exercise_induced_angina
                else "No",

                "Yes"
                if family_history
                else "No",

                daily_steps,
                exercise_minutes,
                stress_score,

                "Yes"
                if diabetes
                else "No",

                "Yes"
                if hypertension
                else "No",

                "Yes"
                if wearable_owner
                else "No"
            ]
        })


        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


        # ====================================================
        # RECOMMENDATION
        # ====================================================

        if probability >= 0.5:

            st.error(
                "⚠️ The model has detected an elevated "
                "predicted risk. Please consult a qualified "
                "healthcare professional for proper evaluation."
            )

        else:

            st.success(
                "✅ The model predicts a lower estimated risk "
                "based on the entered information. Continue "
                "maintaining a healthy lifestyle."
            )


        # ====================================================
        # DISCLAIMER
        # ====================================================

        st.markdown("""
        <div class="info-card">

        <b>⚕️ Important Medical Disclaimer</b>

        <br><br>

        This application is developed for educational,
        demonstration, and research purposes. The prediction
        generated by the machine learning model should not be
        considered a medical diagnosis.

        Always consult a qualified healthcare professional
        for medical advice, diagnosis, or treatment.

        </div>
        """, unsafe_allow_html=True)


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        st.error(
            "❌ Prediction could not be completed."
        )

        st.code(
            str(e)
        )

        st.info(
            """
If you see a feature-name error, the input columns in
app.py do not exactly match the columns used during model
training. In that case, we should modify the UI according
to your actual notebook's feature columns.
"""
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

🫀 <b>CardioPredict AI</b> &nbsp; | &nbsp;
Artificial Neural Network Heart Disease Prediction

<br><br>

Built with Python • Streamlit • TensorFlow • Scikit-learn • Plotly

</div>
""", unsafe_allow_html=True)