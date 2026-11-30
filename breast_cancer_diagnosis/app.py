
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.inspection import permutation_importance


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Breast Cancer AI Dashboard",
    page_icon="🎗️",
    layout="wide"
)


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1120, #172554, #312e81);
    color: white;
}

[data-testid="stSidebar"] {
    background: #111827;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label, span {
    color: #dbeafe;
}

.metric-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.12);
}

[data-testid="stMetricValue"] {
    color: #93c5fd;
}

[data-testid="stForm"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 15px;
    padding: 20px;
}

hr {
    border-color: rgba(255,255,255,0.2);
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("breast_cancer_model.pkl")


# ==========================================
# 4. ROBUST DATASET LOADING
# ==========================================

@st.cache_data
def load_dataset():

    file_path = "wdbc.data.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "wdbc.data.csv file not found in project folder."
        )

    # Automatically detect CSV delimiter
    data = pd.read_csv(
        file_path,
        header=None,
        sep=None,
        engine="python"
    )

    # Remove completely empty columns
    data = data.dropna(axis=1, how="all")

    # Remove completely empty rows
    data = data.dropna(axis=0, how="all").reset_index(drop=True)

    # Get original 30 feature names
    feature_names = list(
        load_breast_cancer().feature_names
    )

    # Find diagnosis column containing B and M
    diagnosis_index = None

    for i in range(data.shape[1]):

        values = (
            data.iloc[:, i]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        unique_values = set(values.unique())

        if (
            {"B", "M"}.issubset(unique_values)
            and unique_values.issubset({"B", "M"})
        ):
            diagnosis_index = i
            break

    # If diagnosis column is not found, stop with useful message
    if diagnosis_index is None:

        raise ValueError(
            f"Could not identify B/M diagnosis column. "
            f"Detected dataset shape: {data.shape}. "
            f"Please check your CSV file."
        )

    diagnosis = (
        data.iloc[:, diagnosis_index]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"B": 0, "M": 1})
    )

    # Features are the 30 columns after diagnosis
    feature_data = data.iloc[:, diagnosis_index + 1:].copy()

    # Convert feature values to numeric
    feature_data = feature_data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove columns that are completely non-numeric
    feature_data = feature_data.dropna(axis=1, how="all")

    # Keep only rows with valid diagnosis and features
    valid_rows = diagnosis.notna()

    diagnosis = diagnosis.loc[valid_rows].reset_index(drop=True)
    feature_data = feature_data.loc[valid_rows].reset_index(drop=True)

    # Remove extra index columns if present
    if feature_data.shape[1] > 30:
        feature_data = feature_data.iloc[:, -30:]

    if feature_data.shape[1] != 30:
        raise ValueError(
            f"Expected 30 numeric features, but found "
            f"{feature_data.shape[1]}. "
            f"Dataset shape detected: {data.shape}"
        )

    feature_data.columns = feature_names

    # Remove rows containing missing feature values
    combined = pd.concat(
        [diagnosis.rename("Diagnosis"), feature_data],
        axis=1
    ).dropna().reset_index(drop=True)

    return combined


# Load both files
try:

    model_data = load_model()
    df = load_dataset()

    model = model_data["model"]
    threshold = float(model_data["threshold"])
    feature_names = model_data["feature_names"]
    medians = model_data["medians"]

    # Check model and dataset feature compatibility
    if list(feature_names) != list(df.columns[1:]):
        raise ValueError(
            "Model feature names do not match dataset feature names."
        )

except Exception as e:

    st.error("Project files could not be loaded.")
    st.exception(e)
    st.stop()


# ==========================================
# 5. PREPARE DATA
# ==========================================

X = df[feature_names]
y = df["Diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)

accuracy = accuracy_score(y_test, test_pred)
precision = precision_score(y_test, test_pred, zero_division=0)
recall = recall_score(y_test, test_pred, zero_division=0)
f1 = f1_score(y_test, test_pred, zero_division=0)
auc = roc_auc_score(y_test, test_prob)


# ==========================================
# 6. SIDEBAR
# ==========================================

st.sidebar.title("🎗️ Breast Cancer AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Prediction",
        "Model Performance",
        "Feature Insights",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("**Algorithm:** Logistic Regression")
st.sidebar.write(f"**Threshold:** {threshold:.2f}")
st.sidebar.write("**Task:** Binary Classification")


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("🎗️ Breast Cancer AI Dashboard")

    st.write(
        "Machine Learning based Breast Cancer Classification "
        "and Data Analytics."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Samples", len(df))
    c2.metric("Total Features", len(feature_names))
    c3.metric("Benign Cases", int((y == 0).sum()))
    c4.metric("Malignant Cases", int((y == 1).sum()))

    st.divider()

    st.subheader("📊 Diagnosis Distribution")

    col1, col2 = st.columns(2)

    with col1:

        counts = y.value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            counts.values,
            labels=["Benign", "Malignant"],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.45}
        )

        ax.set_title("Diagnosis Percentage")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.countplot(
            x=y.map({0: "Benign", 1: "Malignant"}),
            hue=y.map({0: "Benign", 1: "Malignant"}),
            palette=["#38bdf8", "#f472b6"],
            legend=False,
            ax=ax
        )

        ax.set_title("Number of Diagnosis Cases")
        ax.set_xlabel("Diagnosis")
        ax.set_ylabel("Samples")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    st.subheader("📋 Dataset Statistics")

    st.dataframe(
        df.describe().T.style.format("{:.3f}"),
        use_container_width=True
    )

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)


# ==========================================
# 8. PREDICTION
# ==========================================

elif page == "Prediction":

    st.title("🔬 Breast Cancer Prediction")

    st.write(
        "Enter 30 numerical feature values to generate "
        "a machine learning prediction."
    )

    st.info(
        "Default values are the dataset medians. "
        "You can change the values."
    )

    # Correct feature grouping for sklearn feature names
    groups = {
        "Mean Features": [
            f for f in feature_names if f.startswith("mean ")
        ],
        "Standard Error Features": [
            f for f in feature_names if f.endswith(" error")
        ],
        "Worst Features": [
            f for f in feature_names if f.startswith("worst ")
        ]
    }

    values = {}

    with st.form("prediction_form"):

        tabs = st.tabs(list(groups.keys()))

        for tab, (group_name, features) in zip(
            tabs, groups.items()
        ):

            with tab:

                cols = st.columns(2)

                for i, feature in enumerate(features):

                    with cols[i % 2]:

                        values[feature] = st.number_input(
                            feature.title(),
                            min_value=0.0,
                            value=float(medians[feature]),
                            step=0.01,
                            format="%.5f",
                            key=f"input_{feature}"
                        )

        submitted = st.form_submit_button(
            "🚀 Generate Prediction"
        )

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=feature_names
        )

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        prediction = 1 if probability >= threshold else 0

        benign_probability = 1 - probability

        st.divider()
        st.subheader("📋 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:
                st.error("⚠️ MALIGNANT")
                st.write("Model prediction: Malignant")

            else:
                st.success("✅ BENIGN")
                st.write("Model prediction: Benign")

        with col2:

            st.metric(
                "Malignant Probability",
                f"{probability * 100:.2f}%"
            )

            st.metric(
                "Benign Probability",
                f"{benign_probability * 100:.2f}%"
            )

        st.subheader("📊 Probability Comparison")

        prob_df = pd.DataFrame({
            "Diagnosis": ["Benign", "Malignant"],
            "Probability": [
                benign_probability,
                probability
            ]
        })

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.barplot(
            data=prob_df,
            x="Diagnosis",
            y="Probability",
            hue="Diagnosis",
            palette=["#38bdf8", "#f472b6"],
            legend=False,
            ax=ax
        )

        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title("Prediction Probabilities")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.write(f"**Classification threshold:** {threshold:.2f}")

        st.warning(
            "Educational project only. This model is not a "
            "medical diagnostic tool. Consult a qualified "
            "healthcare professional for medical decisions."
        )


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance Analysis")

    st.write(
        "Evaluation of the trained Logistic Regression "
        "model on the held-out test dataset."
    )

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    m2.metric("Precision", f"{precision * 100:.2f}%")
    m3.metric("Recall", f"{recall * 100:.2f}%")
    m4.metric("F1 Score", f"{f1 * 100:.2f}%")
    m5.metric("ROC-AUC", f"{auc:.4f}")

    st.divider()

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, test_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
        ax=ax
    )

    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("Actual Diagnosis")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(y_test, test_prob)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"Logistic Regression (AUC={auc:.3f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        test_pred,
        target_names=["Benign", "Malignant"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.style.format("{:.3f}"),
        use_container_width=True
    )


# ==========================================
# 10. FEATURE INSIGHTS
# ==========================================

elif page == "Feature Insights":

    st.title("🧬 Feature Importance & Insights")

    st.write(
        "Explore the features that influence the trained model."
    )

    st.subheader("Top 10 Important Features")

    with st.spinner("Calculating feature importance..."):

        importance = permutation_importance(
            model,
            X_train,
            y_train,
            scoring="roc_auc",
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance.importances_mean
    }).sort_values(
        "Importance",
        ascending=False
    )

    top = importance_df.head(10).sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top["Feature"],
        top["Importance"]
    )

    ax.set_title("Top 10 Permutation Importances")
    ax.set_xlabel("Decrease in ROC-AUC after shuffling")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Importance Table")

    st.dataframe(
        importance_df.head(10),
        use_container_width=True
    )

    st.divider()

    st.subheader("Correlation Heatmap")

    selected_features = st.multiselect(
        "Select features",
        feature_names,
        default=feature_names[:10]
    )

    if len(selected_features) >= 2:

        corr = df[selected_features].corr()

        fig, ax = plt.subplots(figsize=(11, 7))

        sns.heatmap(
            corr,
            cmap="coolwarm",
            annot=True,
            fmt=".2f",
            center=0,
            ax=ax
        )

        ax.set_title("Feature Correlation Matrix")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    else:
        st.info("Select at least two features.")

    st.divider()

    st.subheader("Feature Distribution")

    selected_feature = st.selectbox(
        "Choose a feature",
        feature_names
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    plot_df = df.copy()
    plot_df["Diagnosis Label"] = plot_df["Diagnosis"].map({
        0: "Benign",
        1: "Malignant"
    })

    sns.histplot(
        data=plot_df,
        x=selected_feature,
        hue="Diagnosis Label",
        kde=True,
        element="step",
        ax=ax
    )

    ax.set_title(f"Distribution: {selected_feature}")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ==========================================
# 11. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.markdown("""
    ## Breast Cancer Diagnosis System

    This project uses supervised Machine Learning to classify
    breast cancer samples into two categories.

    ### Dataset Information

    - Dataset: Wisconsin Breast Cancer Diagnostic
    - Total samples: 569
    - Numerical features: 30
    - Benign samples: 357
    - Malignant samples: 212

    ### Machine Learning Model

    **Logistic Regression**

    Logistic Regression is a supervised classification
    algorithm that estimates the probability of a sample
    belonging to a particular class.

    ### Methodology

    1. Data loading and preprocessing
    2. Exploratory Data Analysis
    3. Stratified train-test split
    4. Feature scaling through Pipeline
    5. Model training and hyperparameter tuning
    6. Model evaluation
    7. Threshold adjustment
    8. Final prediction

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    """)

    st.info(
        "This application is intended for educational "
        "and machine learning demonstration purposes."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center>🎗️ Breast Cancer AI Dashboard | "
    "Python • Scikit-learn • Streamlit</center>",
    unsafe_allow_html=True
)
