# Bank Customer Churn & Retention Analytics

An end-to-end data science project focused on understanding customer churn, identifying high-risk banking customers, segmenting customers into meaningful groups, and supporting data-driven retention strategies.

The project uses Python, machine learning, exploratory data analysis, customer segmentation, and an interactive Streamlit dashboard to transform customer data into actionable business insights.

---

## Project Overview

Customer churn is a major challenge for financial institutions. Losing customers can reduce revenue, weaken customer relationships, and increase customer acquisition costs.

This project analyzes banking customer data to:

- Identify patterns associated with customer churn.
- Understand customer behaviour across demographic and account characteristics.
- Segment customers using K-Means clustering.
- Build machine learning models to predict customer churn.
- Estimate individual customer churn risk.
- Recommend targeted customer retention actions.
- Present findings through an interactive Streamlit dashboard.

## Business Objectives

1. Understand the characteristics of customers who leave the bank.
2. Identify the strongest predictors of customer churn.
3. Discover customer segments with different behavioural characteristics.
4. Develop a predictive model to identify customers at risk of leaving.
5. Support proactive retention strategies using customer risk scores.

## Dataset

The project uses the Bank Customer Churn Modelling dataset.

- **Total observations:** 10,000 customers
- **Original features:** 14
- **Target variable:** `Exited`
- **Churned customers:** 2,037
- **Retained customers:** 7,963
- **Overall churn rate:** 20.37%

The target variable is:

| Value | Meaning |
|---|---|
| 0 | Customer retained |
| 1 | Customer exited |

Customer identifiers and surname fields were excluded from modelling.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data analysis and modelling |
| Pandas & NumPy | Data cleaning and manipulation |
| Matplotlib & Seaborn | Exploratory data visualization |
| Plotly | Interactive visualizations |
| Scikit-learn | Preprocessing, clustering and model evaluation |
| XGBoost | Churn prediction |
| Joblib | Model persistence |
| Streamlit | Interactive analytics dashboard |
| Jupyter Notebook | Data science workflow |
| SQL | Planned analytical querying |

## Project Workflow
