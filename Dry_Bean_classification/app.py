import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Dry Bean AI | Classification",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #080d1b 0%, #101a33 55%, #15132d 100%);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101a32, #17132d);
    border-right: 1px solid #303d60;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 800 !important;
}

p, label {
    color: #cbd5e1;
}

.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(120deg, #312e81, #4338ca, #0e7490);
    border: 1px solid #6366f1;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.3);
}

.hero h1 {
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 15px;
    color: #e0e7ff;
}

.metric-card {
    background: linear-gradient(145deg, #1b2945, #242044);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #39486b;
    min-height: 120px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.metric-label {
    color: #a5b4fc;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: 800;
    margin-top: 10px;
}

.panel {
    background: #17223a;
    padding: 22px;
    border: 1px solid #344361;
    border-radius: 18px;
    margin-bottom: 18px;
}

.result-card {
    background: linear-gradient(120deg, #064e3b, #115e59);
    border: 1px solid #34d399;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-name {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
}

.result-label {
    color: #a7f3d0;
    font-size: 14px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366f1, #06b6d4);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #0891b2);
    color: white;
    border: none;
}

[data-testid="stDataFrame"] {
    border: 1px solid #39486b;
    border-radius: 12px;
}

hr {
    border-color: #344361;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

MODEL_PATH = "dry_bean_model.pkl"
DATASET_PATH = "Dry_Bean_Dataset.xlsx"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found! Please create dry_bean_model.pkl first.")
    st.stop()

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
scaler = model_data["scaler"]
le = model_data["label_encoder"]
feature_names = model_data["feature_names"]

feature_min = model_data.get("feature_min", {})
feature_max = model_data.get("feature_max", {})

if not feature_min or not feature_max:
    st.error("Feature limits missing. Please run Step 17 in your notebook again.")
    st.stop()


# ---------------- LOAD DATASET ----------------

df = None

if os.path.exists(DATASET_PATH):
    try:
        df = pd.read_excel(DATASET_PATH)

        missing_features = [
            name for name in feature_names
            if name not in df.columns
        ]

        if "Class" not in df.columns or missing_features:
            st.error(
                "Dataset columns do not match the trained model. "
                f"Missing columns: {missing_features}; "
                f"'Class' column present: {'Class' in df.columns}."
            )
            st.stop()

    except Exception as exc:
        st.error(f"Could not read {DATASET_PATH}: {exc}")
        st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🫘 DRY BEAN AI")
st.sidebar.caption("Intelligent Classification System")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🔮 Bean Prediction",
        "📊 Data Explorer",
        "📈 Visual Analytics",
        "🎯 Model Performance",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### MODEL STATUS")
st.sidebar.success("Model Loaded Successfully")
st.sidebar.info("Algorithm: Support Vector Machine")

st.sidebar.markdown("---")
st.sidebar.caption("Developed by Muhammad Ezan")


# ---------------- HELPER FUNCTIONS ----------------

def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def load_test_evaluation():

    """Recreate the original stratified 70/15/15 split."""

    if df is None:
        return None

    X_raw = df[feature_names]
    y_raw = le.transform(df["Class"])

    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw,
        y_raw,
        test_size=0.30,
        random_state=42,
        stratify=y_raw
    )

    _, X_test_raw, _, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    X_test_scaled = scaler.transform(X_test_raw)
    predictions = model.predict(X_test_scaled)

    return y_test, predictions


# ---------------- DASHBOARD ----------------

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🫘 Dry Bean Classification</h1>
        <p>AI-powered machine learning platform for intelligent
        dry bean variety identification.</p>
        <p>Explore data, analyze patterns and predict bean varieties.</p>
    </div>
    """, unsafe_allow_html=True)

    if df is not None:
        total_records = len(df)
        total_features = len(feature_names)
        total_classes = df["Class"].nunique()

    else:
        total_records = "N/A"
        total_features = len(feature_names)
        total_classes = len(le.classes_)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("DATASET RECORDS", total_records)

    with c2:
        metric_card("INPUT FEATURES", total_features)

    with c3:
        metric_card("BEAN CLASSES", total_classes)

    with c4:
        metric_card("TEST ACCURACY", "92.36%")

    st.markdown("## ✨ Project Overview")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="panel">
        <h3>🧠 Artificial Intelligence</h3>
        <p>This application uses a Support Vector Machine
        classification model to identify dry bean varieties
        based on their physical measurements.</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="panel">
        <h3>⚡ Smart Prediction</h3>
        <p>Enter bean measurements and receive an instant
        predicted class using the trained machine learning model.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## 🫘 Supported Bean Varieties")

    class_cols = st.columns(4)

    for i, bean_class in enumerate(le.classes_):

        with class_cols[i % 4]:

            st.markdown(
                f"""
                <div class="panel" style="text-align:center;">
                <h3>🫘</h3>
                <b>{bean_class}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    if df is not None:

        st.markdown("## 📊 Bean Class Distribution")

        counts = df["Class"].value_counts()

        fig, ax = plt.subplots(figsize=(10, 4))

        fig.patch.set_facecolor("#17223a")
        ax.set_facecolor("#17223a")

        counts.plot(
            kind="bar",
            ax=ax,
            color="#818cf8"
        )

        ax.set_title(
            "Distribution of Bean Varieties",
            color="white"
        )

        ax.set_xlabel("Bean Class", color="white")
        ax.set_ylabel("Records", color="white")

        ax.tick_params(colors="white")

        ax.spines["bottom"].set_color("#64748b")
        ax.spines["left"].set_color("#64748b")

        st.pyplot(fig)
        plt.close(fig)


# ---------------- PREDICTION ----------------

elif page == "🔮 Bean Prediction":

    st.markdown("## 🔮 Dry Bean Prediction")

    st.write(
        "Choose a real sample from the dataset for a reliable demonstration, "
        "or enter your own bean measurements manually."
    )

    prediction_mode = st.radio(
        "Choose Prediction Method",
        ["Select Dataset Sample", "Manual Input"],
        horizontal=True,
        key="prediction_mode"
    )

    # -------- DATASET SAMPLE PREDICTION --------

    if prediction_mode == "Select Dataset Sample":

        if df is None:

            st.error(
                "Dry_Bean_Dataset.xlsx was not found. "
                "Place it in the same folder as app.py."
            )

        elif "Class" not in df.columns:

            st.error("The dataset must contain a 'Class' column.")

        else:

            available_classes = sorted(
                df["Class"].dropna().unique().tolist()
            )

            selected_class = st.selectbox(
                "Choose the actual bean class",
                available_classes,
                key="sample_class"
            )

            class_samples = df.loc[
                df["Class"] == selected_class,
                feature_names
            ]

            if class_samples.empty:

                st.warning("No samples were found for this class.")

            else:

                sample_number = st.selectbox(
                    "Choose a dataset sample",
                    range(len(class_samples)),
                    format_func=lambda i: f"Sample {i + 1}",
                    key="sample_number"
                )

                selected_sample = class_samples.iloc[sample_number]

                st.markdown("### Selected Bean Measurements")

                st.dataframe(
                    selected_sample.rename("Measurement").to_frame(),
                    use_container_width=True
                )

                if st.button(
                    "🚀 Predict Selected Bean",
                    use_container_width=True
                ):

                    sample_df = pd.DataFrame(
                        [selected_sample.to_dict()],
                        columns=feature_names
                    )

                    sample_df = sample_df.apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if sample_df.isnull().any().any():

                        st.error(
                            "This sample contains missing or "
                            "non-numeric feature values."
                        )

                    else:

                        scaled_sample = scaler.transform(sample_df)

                        predicted_encoded = model.predict(scaled_sample)

                        predicted_class = le.inverse_transform(
                            np.asarray(
                                predicted_encoded,
                                dtype=int
                            )
                        )[0]

                        st.markdown("---")
                        st.markdown("## 🎉 Prediction Result")

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <div class="result-label">
                                    PREDICTED BEAN VARIETY
                                </div>
                                <div class="result-name">
                                    🫘 {predicted_class}
                                </div>
                                <div class="result-label">
                                    Classified by the trained SVM model
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.info(
                            f"Actual dataset class: **{selected_class}**"
                        )

                        if predicted_class == selected_class:

                            st.success(
                                "The model prediction matches "
                                "the actual dataset class."
                            )

                        else:

                            st.warning(
                                "The model prediction differs from "
                                "the actual class for this sample."
                            )

    # -------- MANUAL INPUT PREDICTION --------

    else:

        st.markdown("""
        <div class="panel">
            <h3>📋 Enter Bean Measurements</h3>
            <p>Enter values using the same units and feature ranges
            as the training dataset.</p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("manual_prediction_form"):

            input_values = {}

            cols = st.columns(2)

            for i, feature in enumerate(feature_names):

                minimum = float(feature_min[feature])
                maximum = float(feature_max[feature])

                if not np.isfinite(minimum) or not np.isfinite(maximum):
                    minimum, maximum = 0.0, 100.0

                if maximum <= minimum:
                    maximum = minimum + 1.0

                default = float(
                    (minimum + maximum) / 2.0
                )

                with cols[i % 2]:

                    input_values[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        format="%.5f",
                        key=f"manual_input_{feature}"
                    )

            submitted = st.form_submit_button(
                "🚀 PREDICT BEAN VARIETY",
                use_container_width=True
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_values],
                columns=feature_names
            )

            scaled_input = scaler.transform(input_df)

            prediction = model.predict(scaled_input)[0]

            predicted_class = le.inverse_transform(
                [int(prediction)]
            )[0]

            st.markdown("---")
            st.markdown("## 🎉 Prediction Result")

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        PREDICTED BEAN VARIETY
                    </div>
                    <div class="result-name">
                        🫘 {predicted_class}
                    </div>
                    <div class="result-label">
                        Successfully classified by SVM
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # SVC may not provide calibrated probabilities
            # unless probability=True.

            if hasattr(model, "predict_proba"):

                scores = model.predict_proba(scaled_input)[0]
                score_label = "Model Probability"

            else:

                decision = np.asarray(
                    model.decision_function(scaled_input),
                    dtype=float
                )

                if decision.ndim == 1:
                    decision = np.array([
                        -decision[0],
                        decision[0]
                    ])

                decision = decision.ravel()
                decision = decision - np.max(decision)

                exp_scores = np.exp(decision)

                scores = exp_scores / exp_scores.sum()

                score_label = "Relative Decision Score"

            st.markdown(f"### 📊 {score_label}")

            confidence_df = pd.DataFrame({
                "Bean Class": le.classes_,
                "Score": scores
            }).sort_values(
                "Score",
                ascending=False
            )

            st.bar_chart(
                confidence_df.set_index("Bean Class"),
                color="#818cf8"
            )

            if not hasattr(model, "predict_proba"):

                st.caption(
                    "SVM relative decision scores are normalized for display; "
                    "they are not calibrated probabilities."
                )


# ---------------- DATA EXPLORER ----------------

elif page == "📊 Data Explorer":

    st.markdown("## 📊 Dataset Explorer")

    if df is None:

        st.error("Dry_Bean_Dataset.xlsx not found in project folder.")
        st.stop()

    st.write("Explore the original Dry Bean dataset.")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("TOTAL ROWS", len(df))

    with c2:
        metric_card("TOTAL COLUMNS", len(df.columns))

    with c3:
        metric_card(
            "MISSING VALUES",
            int(df.isnull().sum().sum())
        )

    st.markdown("### 🔍 Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.markdown("### 📈 Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.markdown("### 🧹 Data Quality")

    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        quality,
        use_container_width=True
    )

    st.write(
        "Duplicate Records:",
        df.duplicated().sum()
    )


# ---------------- VISUAL ANALYTICS ----------------

elif page == "📈 Visual Analytics":

    st.markdown("## 📈 Visual Analytics")

    if df is None:

        st.error("Dataset file is missing.")
        st.stop()

    st.markdown("### 1. Bean Class Distribution")

    fig, ax = plt.subplots(figsize=(11, 5))

    fig.patch.set_facecolor("#17223a")
    ax.set_facecolor("#17223a")

    sns.countplot(
        data=df,
        x="Class",
        hue="Class",
        legend=False,
        palette="viridis",
        ax=ax
    )

    ax.set_title(
        "Bean Class Distribution",
        color="white"
    )

    ax.set_xlabel("Bean Variety", color="white")
    ax.set_ylabel("Count", color="white")

    ax.tick_params(
        axis="x",
        rotation=35,
        colors="white"
    )

    ax.tick_params(
        axis="y",
        colors="white"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 2. Feature Correlation")

    corr = df[feature_names].corr()

    fig, ax = plt.subplots(figsize=(13, 9))

    fig.patch.set_facecolor("#17223a")

    sns.heatmap(
        corr,
        cmap="coolwarm",
        annot=True,
        fmt=".1f",
        linewidths=0.3,
        ax=ax
    )

    ax.set_title(
        "Feature Correlation Heatmap",
        color="white"
    )

    ax.tick_params(colors="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 3. Feature Distribution")

    selected_feature = st.selectbox(
        "Select a feature",
        feature_names
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor("#17223a")
    ax.set_facecolor("#17223a")

    sns.histplot(
        data=df,
        x=selected_feature,
        hue="Class",
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {selected_feature}",
        color="white"
    )

    ax.tick_params(colors="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 4. Feature Box Plot")

    selected_box = st.selectbox(
        "Choose feature for box plot",
        feature_names,
        key="box_feature"
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    fig.patch.set_facecolor("#17223a")
    ax.set_facecolor("#17223a")

    sns.boxplot(
        data=df,
        x="Class",
        y=selected_box,
        hue="Class",
        legend=False,
        palette="Set2",
        ax=ax
    )

    ax.tick_params(
        axis="x",
        rotation=35,
        colors="white"
    )

    ax.tick_params(
        axis="y",
        colors="white"
    )

    ax.set_title(
        "Feature Comparison by Bean Class",
        color="white"
    )

    st.pyplot(fig)
    plt.close(fig)


# ---------------- MODEL PERFORMANCE ----------------

elif page == "🎯 Model Performance":

    st.markdown("## 🎯 Model Performance")

    st.markdown("""
    <div class="hero">
        <h1>Support Vector Machine</h1>
        <p>Final selected machine learning model</p>
    </div>
    """, unsafe_allow_html=True)

    if df is None:

        st.error("Dataset file is required for evaluation.")
        st.stop()

    evaluation = load_test_evaluation()

    if evaluation is None:

        st.error("Unable to evaluate model.")
        st.stop()

    y_true, y_pred = evaluation

    test_acc = accuracy_score(y_true, y_pred)

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TEST ACCURACY",
            f"{test_acc * 100:.2f}%"
        )

    with c2:
        metric_card(
            "TEST RECORDS",
            len(y_true)
        )

    with c3:
        metric_card(
            "CLASS COUNT",
            len(le.classes_)
        )

    st.markdown("### 📋 Classification Report")

    report = classification_report(
        y_true,
        y_pred,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.markdown("### 🔥 Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    fig.patch.set_facecolor("#17223a")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="mako",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        ax=ax
    )

    ax.set_xlabel(
        "Predicted Class",
        color="white"
    )

    ax.set_ylabel(
        "Actual Class",
        color="white"
    )

    ax.set_title(
        "SVM Confusion Matrix",
        color="white"
    )

    ax.tick_params(colors="white")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 📊 Performance Summary")

    st.write(
        f"**Accuracy:** {test_acc * 100:.2f}%"
    )

    st.write(
        f"**Macro F1 Score:** "
        f"{report['macro avg']['f1-score'] * 100:.2f}%"
    )

    st.write(
        f"**Weighted F1 Score:** "
        f"{report['weighted avg']['f1-score'] * 100:.2f}%"
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "ℹ️ About Project":

    st.markdown("## ℹ️ About Dry Bean Classification")

    st.markdown("""
    <div class="panel">
        <h3>🫘 Project Introduction</h3>
        <p>
        Dry Bean Classification is a machine learning project
        designed to classify dry bean varieties using physical
        measurements extracted from bean images.
        </p>
    </div>

    <div class="panel">
        <h3>⚙️ Machine Learning Workflow</h3>
        <p>1. Dataset Loading</p>
        <p>2. Exploratory Data Analysis</p>
        <p>3. Label Encoding</p>
        <p>4. Training, Validation and Testing Split</p>
        <p>5. Feature Scaling</p>
        <p>6. Model Training and Comparison</p>
        <p>7. Final Model Evaluation</p>
        <p>8. Streamlit Deployment</p>
    </div>

    <div class="panel">
        <h3>🧠 Selected Algorithm</h3>
        <p>Support Vector Machine (SVM)</p>
        <p>Test Accuracy: 92.36%</p>
        <p>Classification Categories: 7</p>
    </div>

    <div class="panel">
        <h3>🛠️ Technologies Used</h3>
        <p>Python | Pandas | NumPy | Scikit-learn</p>
        <p>Matplotlib | Seaborn | Streamlit</p>
    </div>

    <div class="panel">
        <h3>👨‍💻 Developer</h3>
        <p>Muhammad Ezan</p>
        <p>Introduction to AI</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:15px; color:#94a3b8;">
        🫘 Dry Bean AI Classification Dashboard
        <br>
        Built with Python, Machine Learning & Streamlit
        <br>
        © 2026 Muhammad Ezan
    </div>
    """,
    unsafe_allow_html=True
)