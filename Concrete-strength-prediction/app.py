
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Concrete Strength AI",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #172554, #312e81);
    color: white;
}

[data-testid="stSidebar"] {
    background: #111827;
}

h1, h2, h3, p, label {
    color: white !important;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.15);
}

div.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
    font-weight: bold;
    border: none;
    width: 100%;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND DATASET
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("concrete_model.pkl")


@st.cache_data
def load_data():
    data = pd.read_csv("concrete_data.csv")
    return data


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()


target = "Strength"
features = [col for col in df.columns if col != target]

if target not in df.columns or len(features) != 8:
    st.error("Dataset columns are not in the expected format.")
    st.stop()

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🏗️ Concrete AI")
st.sidebar.markdown("Machine Learning Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Strength Prediction",
        "Model Performance",
        "Feature Importance",
        "Dataset Analysis",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.info("Model: Gradient Boosting Regressor")

# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("🏗️ Concrete Strength Prediction")
st.markdown(
    "### Intelligent Concrete Strength Analysis Using Machine Learning"
)

st.divider()

# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "Dashboard":

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", len(df))
    col2.metric("Input Features", len(features))
    col3.metric("Training Samples", 824)
    col4.metric("Testing Samples", 206)

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Strength Distribution")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.histplot(
            df[target],
            kde=True,
            ax=ax
        )

        ax.set_xlabel("Concrete Strength")
        ax.set_ylabel("Frequency")
        ax.set_title("Concrete Strength Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Strength Statistics")

        st.dataframe(
            df[target].describe().to_frame().round(2),
            use_container_width=True
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# ==================================================
# PAGE 2: PREDICTION
# ==================================================

elif page == "Strength Prediction":

    st.subheader("Enter Concrete Ingredients")

    st.write(
        "Enter the concrete composition values below "
        "to predict its compressive strength."
    )

    medians = df[features].median()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        input_values = {}

        for i, feature in enumerate(features):

            current_col = col1 if i % 2 == 0 else col2

            with current_col:

                input_values[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=float(medians[feature]),
                    step=1.0,
                    format="%.2f"
                )

        submitted = st.form_submit_button(
            "Predict Concrete Strength"
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Concrete Strength",
            f"{prediction:.2f} MPa"
        )

        st.success(
            f"Your predicted concrete strength is {prediction:.2f} MPa."
        )

        st.caption(
            "This is an educational ML prediction, not a substitute "
            "for laboratory testing or engineering approval."
        )

# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.subheader("Gradient Boosting Model Evaluation")

    X = df[features]
    y = df[target]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{mae:.3f}")
    c2.metric("MSE", f"{mse:.3f}")
    c3.metric("RMSE", f"{rmse:.3f}")
    c4.metric("R² Score", f"{r2:.4f}")

    st.divider()

    st.subheader("Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--"
    )

    ax.set_xlabel("Actual Strength")
    ax.set_ylabel("Predicted Strength")
    ax.set_title("Actual vs Predicted Concrete Strength")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Testing Results")

    comparison = pd.DataFrame({
        "Actual Strength": y_test.values,
        "Predicted Strength": predictions,
        "Error": np.abs(y_test.values - predictions)
    })

    st.dataframe(
        comparison.head(25).round(2),
        use_container_width=True
    )

# ==================================================
# PAGE 4: FEATURE IMPORTANCE
# ==================================================

elif page == "Feature Importance":

    st.subheader("Feature Importance Analysis")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Gradient Boosting Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance Values")

    st.dataframe(
        importance.round(4),
        use_container_width=True
    )

# ==================================================
# PAGE 5: DATASET ANALYSIS
# ==================================================

elif page == "Dataset Analysis":

    st.subheader("Correlation Analysis")

    correlation = df.corr()

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Feature Distribution")

    selected_feature = st.selectbox(
        "Select Feature",
        features
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        df[selected_feature],
        kde=True,
        ax=ax
    )

    ax.set_title(f"{selected_feature} Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Missing Values")

    missing = df.isnull().sum().to_frame("Missing Values")

    st.dataframe(missing, use_container_width=True)

# ==================================================
# PAGE 6: ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.subheader("About This Project")

    st.markdown("""
    This project predicts concrete compressive strength
    using Machine Learning.

    **Dataset:** Concrete Compressive Strength

    **Problem Type:** Regression

    **Best Model:** Gradient Boosting Regressor

    **Training Split:** 80%

    **Testing Split:** 20%

    **Evaluation Metrics:**
    - Mean Absolute Error (MAE)
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - R² Score

    The model predicts concrete strength using eight
    concrete composition and age features.
    """)

    st.info(
        "This application is developed for educational "
        "and machine learning demonstration purposes."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Concrete Strength Prediction | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
