import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Bank Customer Churn Analytics",
    page_icon="🏦",
    layout="wide"
)
# PROFESSIONAL SIDEBAR

st.sidebar.title("🏦 Bank Analytics")

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write("**Project:** Customer Churn Analytics")

st.sidebar.write("**Model:** XGBoost")

st.sidebar.write("**Dataset:** 10,000 Customers")

st.sidebar.write("**Purpose:** Customer Retention")

st.sidebar.markdown("---")

st.sidebar.subheader("Model Performance")

st.sidebar.metric("Test Accuracy", "85.25%")

st.sidebar.metric("Churn Recall", "60.69%")

st.sidebar.metric("Churn F1 Score", "62.61%")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Bank Customer Churn & Retention Analytics | 2026"
)
# PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "customer_churn_risk_scores.csv"

MODEL_PATH = BASE_DIR / "models" / "xgboost_churn_model.joblib"

# LOAD DATA
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()

# DASHBOARD TITLE
st.title("🏦 Bank Customer Churn & Retention Analytics")

st.markdown(
    "An interactive analytics platform for identifying "
    "customers at risk of leaving and supporting retention decisions."
)

st.divider()

# EXECUTIVE OVERVIEW

st.success("Customer risk data and prediction model loaded successfully.")

st.header("Executive Overview")

total_customers = len(df)

high_risk = (df["RiskCategory"] == "High Risk").sum()
medium_risk = (df["RiskCategory"] == "Medium Risk").sum()
low_risk = (df["RiskCategory"] == "Low Risk").sum()

actual_churn_rate = df["Exited"].mean() * 100

average_churn_probability = (
    df["ChurnProbability"].mean() * 100
)

# KPI CARDS
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Actual Churn Rate",
    f"{actual_churn_rate:.2f}%"
)

col3.metric(
    "High-Risk Customers",
    f"{high_risk:,}"
)

col4.metric(
    "Medium-Risk Customers",
    f"{medium_risk:,}"
)

col5.metric(
    "Average Churn Probability",
    f"{average_churn_probability:.2f}%"
)

st.divider()

# RISK DISTRIBUTION
st.subheader("Customer Risk Distribution")

risk_counts = (
    df["RiskCategory"]
    .value_counts()
    .reset_index()
)

risk_counts.columns = ["Risk Category", "Customers"]

fig = px.pie(
    risk_counts,
    names="Risk Category",
    values="Customers",
    hole=0.45,
    title="Distribution of Customer Risk"
)

st.plotly_chart(fig, use_container_width=True)

# CUSTOMER BEHAVIOUR ANALYSIS

st.header("Customer Behaviour & Geographic Analysis")

col1, col2 = st.columns(2)

# CHURN BY GEOGRAPHY
with col1:

    geography_churn = (
        df.groupby("Geography", as_index=False)
        .agg(
            ChurnRate=("Exited", "mean"),
            Customers=("Exited", "count")
        )
    )

    geography_churn["ChurnRate"] *= 100

    fig_geo = px.bar(
        geography_churn,
        x="Geography",
        y="ChurnRate",
        text="ChurnRate",
        title="Actual Churn Rate by Geography",
        labels={"ChurnRate": "Churn Rate (%)"},
        color="Geography"
    )

    st.plotly_chart(fig_geo, use_container_width=True)


# CHURN BY GENDER
with col2:

    gender_churn = (
        df.groupby("Gender", as_index=False)
        .agg(
            ChurnRate=("Exited", "mean"),
            Customers=("Exited", "count")
        )
    )

    gender_churn["ChurnRate"] *= 100

    fig_gender = px.bar(
        gender_churn,
        x="Gender",
        y="ChurnRate",
        text="ChurnRate",
        title="Actual Churn Rate by Gender",
        labels={"ChurnRate": "Churn Rate (%)"},
        color="Gender"
    )

    st.plotly_chart(fig_gender, use_container_width=True)


st.divider()

col3, col4 = st.columns(2)


# CHURN BY AGE
with col3:

    fig_age = px.histogram(
        df,
        x="Age",
        color="Exited",
        nbins=30,
        barmode="overlay",
        title="Customer Age Distribution by Churn",
        labels={"Exited": "Churn Status"}
    )

    st.plotly_chart(fig_age, use_container_width=True)


# CHURN BY NUMBER OF PRODUCTS
with col4:

    product_churn = (
        df.groupby("NumOfProducts", as_index=False)
        .agg(
            ChurnRate=("Exited", "mean"),
            Customers=("Exited", "count")
        )
    )

    product_churn["ChurnRate"] *= 100

    fig_products = px.bar(
        product_churn,
        x="NumOfProducts",
        y="ChurnRate",
        text="ChurnRate",
        title="Actual Churn Rate by Number of Products",
        labels={"ChurnRate": "Churn Rate (%)"}
    )

    st.plotly_chart(fig_products, use_container_width=True)

# CUSTOMER RISK EXPLORER

st.divider()

st.header("Customer Risk Explorer")

st.markdown(
    "Explore customers based on their predicted churn risk "
    "and identify those requiring retention attention."
)

# FILTERS
col1, col2, col3 = st.columns(3)

with col1:
    selected_risk = st.selectbox(
        "Risk Category",
        ["All", "High Risk", "Medium Risk", "Low Risk"]
    )

with col2:
    selected_geography = st.selectbox(
        "Geography",
        ["All"] + sorted(df["Geography"].unique().tolist())
    )

with col3:
    selected_gender = st.selectbox(
        "Gender",
        ["All"] + sorted(df["Gender"].unique().tolist())
    )

# APPLY FILTERS
filtered_df = df.copy()

if selected_risk != "All":
    filtered_df = filtered_df[
        filtered_df["RiskCategory"] == selected_risk
    ]

if selected_geography != "All":
    filtered_df = filtered_df[
        filtered_df["Geography"] == selected_geography
    ]

if selected_gender != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == selected_gender
    ]

# DISPLAY RESULTS
st.subheader("Filtered Customer Records")

st.write(
    f"Customers found: {len(filtered_df):,}"
)

display_columns = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Balance",
    "NumOfProducts",
    "IsActiveMember",
    "ChurnProbability",
    "RiskCategory",
    "RetentionAction"
]

st.dataframe(
    filtered_df[display_columns].assign(
        ChurnProbability=lambda x:
        (x["ChurnProbability"] * 100).round(2)
    ),
    use_container_width=True,
    hide_index=True
)

# DOWNLOAD FILTERED RESULTS
csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Records",
    data=csv_data,
    file_name="filtered_customer_risk_records.csv",
    mime="text/csv"
)

# INDIVIDUAL CUSTOMER CHURN PREDICTION

st.divider()

st.header("Individual Customer Churn Prediction")

st.write(
    "Enter customer details below to estimate their probability of leaving the bank."
)

with st.form("customer_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input(
            "Credit Score", 300, 900, 650
        )

        geography = st.selectbox(
            "Geography", ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender", ["Female", "Male"]
        )

        age = st.number_input(
            "Age", 18, 100, 35
        )

    with col2:
        tenure = st.number_input(
            "Tenure (Years)", 0, 10, 5
        )

        balance = st.number_input(
            "Account Balance", min_value=0.0, value=50000.0
        )

        num_products = st.selectbox(
            "Number of Products", [1, 2, 3, 4]
        )

    with col3:
        has_credit_card = st.selectbox(
            "Has Credit Card", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        active_member = st.selectbox(
            "Active Member", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=75000.0
        )

    submitted = st.form_submit_button(
        "Predict Churn Risk",
        use_container_width=True
    )

if submitted:

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_credit_card,
        "IsActiveMember": active_member,
        "EstimatedSalary": estimated_salary
    }])

    probability = model.predict_proba(customer)[0][1]

    if probability < 0.20:
        risk = "Low Risk"
        action = "Maintain relationship and monitor engagement"

    elif probability < 0.35:
        risk = "Medium Risk"
        action = "Targeted engagement and account review"

    else:
        risk = "High Risk"
        action = "Priority retention call and personalized offer"

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Customer Risk",
            risk
        )

    st.progress(float(probability))

    st.info(
        f"Recommended Retention Action: {action}"
    )

    st.caption(
        "This is a statistical risk estimate, not a guarantee "
        "that the customer will leave."
    )


# ADVANCED CHURN ANALYTICS

st.divider()

st.header("Advanced Churn Analytics")

col1, col2 = st.columns(2)

# CHURN PROBABILITY DISTRIBUTION
with col1:

    fig_probability = px.histogram(
        df,
        x="ChurnProbability",
        nbins=30,
        title="Distribution of Predicted Churn Probabilities",
        labels={
            "ChurnProbability": "Churn Probability"
        }
    )

    fig_probability.update_xaxes(tickformat=".0%")

    st.plotly_chart(
        fig_probability,
        use_container_width=True
    )


# ACTUAL CHURN BY RISK CATEGORY
with col2:

    risk_performance = (
        df.groupby("RiskCategory", observed=False)
        .agg(
            ActualChurnRate=("Exited", "mean"),
            Customers=("Exited", "count")
        )
        .reset_index()
    )

    risk_performance["ActualChurnRate"] *= 100

    fig_risk = px.bar(
        risk_performance,
        x="RiskCategory",
        y="ActualChurnRate",
        text="ActualChurnRate",
        title="Actual Churn Rate by Predicted Risk Category",
        labels={
            "ActualChurnRate": "Actual Churn Rate (%)"
        },
        color="RiskCategory"
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )


# RETENTION ACTION DISTRIBUTION
st.subheader("Retention Action Distribution")

action_counts = (
    df["RetentionAction"]
    .value_counts()
    .reset_index()
)

action_counts.columns = ["Retention Action", "Customers"]

fig_actions = px.bar(
    action_counts,
    x="Customers",
    y="Retention Action",
    orientation="h",
    title="Customers by Recommended Retention Action",
    text="Customers"
)

st.plotly_chart(
    fig_actions,
    use_container_width=True
)


# MODEL FEATURE IMPORTANCE
st.subheader("Top Churn Predictors")

feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    model.named_steps["classifier"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
}).sort_values(
    "Importance",
    ascending=False
).head(13)

fig_importance = px.bar(
    importance_df.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    title="XGBoost Feature Importance"
)

st.plotly_chart(
    fig_importance,
    use_container_width=True
)

# DASHBOARD FOOTER

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    <h4>Bank Customer Churn & Retention Analytics</h4>

    Developed using Python, XGBoost, Streamlit and Plotly.

    Data-driven insights for smarter customer retention.

    Portfolio Data Science Project | 2026

    </div>
    """,
    unsafe_allow_html=True
)