import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="AI Breast Cancer Detection",
    page_icon="🩺",
    layout="wide"
)

# Load Model and Scaler
model = joblib.load("knn_classifier.pkl")
scaler = joblib.load("scaler.pkl")

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.stButton>button {
    width: 100%;
    height: 3em;
    border-radius: 12px;
    font-size: 18px;
    font-weight: bold;
    background-color: #ff4b4b;
    color: white;
}

.stButton>button:hover {
    background-color: #ff1e1e;
    color: white;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}

.safe {
    background-color: #d4edda;
    color: #155724;
}

.danger {
    background-color: #f8d7da;
    color: #721c24;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
# 🩺 AI Breast Cancer Detection System
### KNN Classification with Hyperparameter Tuning
""")

st.write("---")

# Sidebar
st.sidebar.title("📌 About Project")

st.sidebar.info("""
This application predicts whether a tumor is:

✅ Benign  
❌ Malignant

using:

- KNN Classification
- Feature Scaling
- GridSearchCV
- Streamlit Dashboard
""")

st.sidebar.write("---")

st.sidebar.subheader("📊 Model Information")

st.sidebar.write("Algorithm: KNN Classifier")

st.sidebar.write("Scaling: StandardScaler")

st.sidebar.write("Hyperparameter Tuning: GridSearchCV")

# Input Section
col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("📏 Tumor Shape")

    radius_mean = st.slider(
        "Radius Mean",
        5.0,
        30.0,
        14.0
    )

    texture_mean = st.slider(
        "Texture Mean",
        5.0,
        40.0,
        15.0
    )

    perimeter_mean = st.slider(
        "Perimeter Mean",
        40.0,
        200.0,
        90.0
    )

with col2:

    st.subheader("📐 Tumor Structure")

    area_mean = st.slider(
        "Area Mean",
        100.0,
        2500.0,
        500.0
    )

    smoothness_mean = st.slider(
        "Smoothness Mean",
        0.0,
        1.0,
        0.1
    )

    compactness_mean = st.slider(
        "Compactness Mean",
        0.0,
        1.0,
        0.1
    )

with col3:

    st.subheader("🔬 Cell Details")

    concavity_mean = st.slider(
        "Concavity Mean",
        0.0,
        1.0,
        0.1
    )

    concave_points_mean = st.slider(
        "Concave Points Mean",
        0.0,
        1.0,
        0.05
    )

    symmetry_mean = st.slider(
        "Symmetry Mean",
        0.0,
        1.0,
        0.2
    )

st.write("---")

# Predict Button
if st.button("🔍 Analyze Tumor"):

    # Input Data
    data = np.array([[
        radius_mean,
        texture_mean,
        perimeter_mean,
        area_mean,
        smoothness_mean,
        compactness_mean,
        concavity_mean,
        concave_points_mean,
        symmetry_mean,
        0.06
    ]])

    # Add remaining dummy features
    remaining = np.zeros((1, 20))

    final_data = np.concatenate((data, remaining), axis=1)

    # Scale Data
    scaled_data = scaler.transform(final_data)

    # Prediction
    prediction = model.predict(scaled_data)

    # Probability
    probability = model.predict_proba(scaled_data)

    benign_prob = probability[0][1] * 100
    malignant_prob = probability[0][0] * 100

    st.write("---")

    # Result Display
    if prediction[0] == 1:

        st.markdown(f"""
        <div class="result-box safe">
        ✅ BENIGN TUMOR DETECTED
        <br><br>
        Confidence: {benign_prob:.2f}%
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class="result-box danger">
        ⚠️ MALIGNANT TUMOR DETECTED
        <br><br>
        Confidence: {malignant_prob:.2f}%
        </div>
        """, unsafe_allow_html=True)

    st.write("---")

    # Metrics
    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Benign Probability", f"{benign_prob:.2f}%")

    with m2:
        st.metric("Malignant Probability", f"{malignant_prob:.2f}%")

    with m3:
        st.metric("Model Used", "KNN")

    st.write("---")

    # Feature Visualization
    st.subheader("📈 Tumor Feature Analysis")

    features = [
        "Radius",
        "Texture",
        "Perimeter",
        "Area",
        "Smoothness",
        "Compactness",
        "Concavity",
        "Concave Points",
        "Symmetry"
    ]

    values = [
        radius_mean,
        texture_mean,
        perimeter_mean,
        area_mean,
        smoothness_mean,
        compactness_mean,
        concavity_mean,
        concave_points_mean,
        symmetry_mean
    ]

    fig2, ax2 = plt.subplots(figsize=(10,4))

    ax2.plot(features, values, marker='o')

    plt.xticks(rotation=45)

    plt.title("Tumor Measurements")

    st.pyplot(fig2)

