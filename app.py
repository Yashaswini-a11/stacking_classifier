import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix

st.set_page_config(
    page_title="Stacking Classification App",
    layout="wide"
)

st.title(" Breast Cancer Prediction using Stacking Classifier")

st.markdown("---")

# Load Model and Scaler
model = joblib.load("stacking_classifier_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load Dataset
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(
    data.target,
    name="Target"
)

df = pd.concat(
    [X, y],
    axis=1
)

# Sidebar
st.sidebar.header("Navigation")

option = st.sidebar.selectbox(
    "Select Section",
    [
        "Dataset",
        "Visualization",
        "Prediction"
    ]
)

# Dataset Section

if option == "Dataset":

    st.subheader("Breast Cancer Dataset")

    st.dataframe(df.head())

    st.write("Shape of Dataset:", df.shape)

    st.write("Missing Values")

    st.write(df.isnull().sum())

    st.write("Statistical Summary")

    st.dataframe(df.describe())

# Visualization Section

elif option == "Visualization":

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Target Distribution")

    st.bar_chart(
        df["Target"].value_counts()
    )

# Prediction Section

elif option == "Prediction":

    st.subheader(
        "Enter Tumor Details"
    )

    mean_radius = st.number_input(
        "Mean Radius",
        value=14.0
    )

    mean_texture = st.number_input(
        "Mean Texture",
        value=19.0
    )

    mean_perimeter = st.number_input(
        "Mean Perimeter",
        value=90.0
    )

    mean_area = st.number_input(
        "Mean Area",
        value=650.0
    )

    mean_smoothness = st.number_input(
        "Mean Smoothness",
        value=0.10
    )

    mean_compactness = st.number_input(
        "Mean Compactness",
        value=0.10
    )

    mean_concavity = st.number_input(
        "Mean Concavity",
        value=0.10
    )

    mean_concave_points = st.number_input(
        "Mean Concave Points",
        value=0.05
    )

    mean_symmetry = st.number_input(
        "Mean Symmetry",
        value=0.20
    )

    mean_fractal_dimension = st.number_input(
        "Mean Fractal Dimension",
        value=0.06
    )

    # Remaining 20 Features Default Values

    remaining_features = [
        0.5, 0.8, 3.0, 40.0, 0.01,
        0.02, 0.03, 0.01, 0.02, 0.003,
        16.0, 25.0, 110.0, 900.0, 0.15,
        0.25, 0.30, 0.10, 0.30, 0.08
    ]

    if st.button("Predict"):

        input_data = np.array([[
            mean_radius,
            mean_texture,
            mean_perimeter,
            mean_area,
            mean_smoothness,
            mean_compactness,
            mean_concavity,
            mean_concave_points,
            mean_symmetry,
            mean_fractal_dimension,
            *remaining_features
        ]])

        scaled_data = scaler.transform(
            input_data
        )

        prediction = model.predict(
            scaled_data
        )

        if prediction[0] == 1:

            st.success(
                "Prediction: Benign Tumor"
            )

        else:

            st.error(
                "Prediction: Malignant Tumor"
            )

st.markdown("---")

