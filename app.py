"""app.py
Streamlit Web Application for Customer Churn Prediction System.
Provides 5 interactive pages:
1. Dashboard
2. Customer Analysis
3. Churn Prediction
4. Model Performance
5. About Project
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from src import data_preprocessing, eda, predict


STORAGE_DIR = os.path.join(ROOT_DIR, "models")
PIPELINE_PATH = os.path.join(STORAGE_DIR, "preprocessing_pipeline.pkl")
METADATA_PATH = os.path.join(STORAGE_DIR, "metadata.json")
DATA_PATH = os.path.join(ROOT_DIR, "data", "customer_churn.csv")

MODEL_PATHS = {
    "Random Forest": os.path.join(STORAGE_DIR, "random_forest.pkl"),
    "Logistic Regression": os.path.join(STORAGE_DIR, "logistic_regression.pkl"),
    "Decision Tree": os.path.join(STORAGE_DIR, "decision_tree.pkl"),
    "Artificial Neural Network (ANN)": os.path.join(STORAGE_DIR, "churn_ann.keras"),
}


@st.cache_data
def load_churn_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data
def load_metadata():
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            return json.load(f)
    return None


@st.cache_resource
def load_pipeline_artifact():
    if os.path.exists(PIPELINE_PATH):
        return predict.load_pipeline(PIPELINE_PATH)
    return None


@st.cache_resource
def load_model_artifact(path: str):
    if os.path.exists(path):
        return predict.load_model(path)
    return None


def main():
    st.set_page_config(
        page_title="Customer Churn Prediction System",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.sidebar.title("📌 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Dashboard", "Customer Analysis", "Churn Prediction", "Model Performance", "About Project"]
    )

    df = load_churn_data()
    pipeline = load_pipeline_artifact()
    metadata = load_metadata()

    # PAGE 1: DASHBOARD
    if page == "Dashboard":
        st.title("📊 Customer Churn Dashboard")
        st.write("Real-time operational summary and key churn metrics.")

        if df is None:
            st.error("⚠️ Dataset `customer_churn.csv` not found in `data/` directory.")
            return

        df_clean = data_preprocessing.preprocess_dataframe(df)
        total_customers = len(df_clean)
        churned_customers = int(df_clean["Churn"].sum())
        churn_rate = (churned_customers / total_customers) * 100
        avg_monthly = df_clean["MonthlyCharges"].mean()
        avg_tenure = df_clean["tenure"].mean()

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Customers", f"{total_customers:,}")
        col2.metric("Churned Customers", f"{churned_customers:,}")
        col3.metric("Churn Rate", f"{churn_rate:.2f}%")
        col4.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")
        col5.metric("Avg Tenure", f"{avg_tenure:.1f} mos")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Customer Churn Ratio")
            fig1 = eda.plot_churn_distribution(df)
            st.pyplot(fig1)
        with c2:
            st.subheader("Churn Distribution by Contract Type")
            fig2 = eda.plot_churn_by_contract(df)
            st.pyplot(fig2)

        st.markdown("---")
        c3, c4 = st.columns(2)
        with c3:
            st.subheader("Tenure Distribution")
            fig3 = eda.plot_tenure_distribution(df)
            st.pyplot(fig3)
        with c4:
            st.subheader("Monthly Charges Distribution")
            fig4 = eda.plot_monthly_charges_distribution(df)
            st.pyplot(fig4)

    # PAGE 2: CUSTOMER ANALYSIS (EDA & STATS)
    elif page == "Customer Analysis":
        st.title("📈 Exploratory Data Analysis & Statistical Summary")
        if df is None:
            st.error("⚠️ Dataset not found.")
            return

        st.subheader("1. Descriptive Statistics")
        stats_df = eda.get_descriptive_stats(df)
        st.dataframe(stats_df, use_container_width=True)

        st.markdown("---")
        st.subheader("2. Exploratory Visualizations")

        selected_plot = st.selectbox(
            "Choose Visualization",
            [
                "1. Churn Overall Distribution",
                "2. Churn by Gender",
                "3. Churn by Contract Type",
                "4. Churn by Internet Service",
                "5. Churn by Payment Method",
                "6. Tenure Distribution",
                "7. Monthly Charges Distribution",
                "8. Correlation Heatmap",
            ]
        )

        if "1. Churn Overall" in selected_plot:
            fig = eda.plot_churn_distribution(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Approx ~26.5% of overall customers have churned.")

        elif "2. Churn by Gender" in selected_plot:
            fig = eda.plot_churn_by_gender(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Churn rate is virtually balanced between Male and Female customers.")

        elif "3. Churn by Contract" in selected_plot:
            fig = eda.plot_churn_by_contract(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Customers with Month-to-month contracts have dramatically higher churn compared to 1-Year or 2-Year contracts.")

        elif "4. Churn by Internet" in selected_plot:
            fig = eda.plot_churn_by_internet(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Fiber optic subscribers experience the highest churn rate among internet service categories.")

        elif "5. Churn by Payment" in selected_plot:
            fig = eda.plot_churn_by_payment(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Electronic check payment method shows significantly higher churn than automated credit card or bank transfer.")

        elif "6. Tenure Distribution" in selected_plot:
            fig = eda.plot_tenure_distribution(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Newer customers (tenure < 12 months) are at the highest risk of leaving.")

        elif "7. Monthly Charges" in selected_plot:
            fig = eda.plot_monthly_charges_distribution(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Higher monthly charges ($70 - $110) correlate with increased churn rates.")

        elif "8. Correlation Heatmap" in selected_plot:
            fig = eda.plot_correlation_heatmap(df)
            st.pyplot(fig)
            st.caption("💡 **Insight:** Tenure has a strong negative correlation with Churn, while MonthlyCharges shows a positive correlation.")

    # PAGE 3: CHURN PREDICTION
    elif page == "Churn Prediction":
        st.title("🔮 Predict Customer Churn")
        st.write("Fill in customer attributes below to generate instant real-time churn prediction and risk assessment.")

        if pipeline is None:
            st.error("⚠️ Preprocessing pipeline not found. Please run `python src/run_training.py` first.")
            return

        selected_model_name = st.selectbox("Select ML/DL Model for Inference", list(MODEL_PATHS.keys()))
        model_path = MODEL_PATHS[selected_model_name]

        if not os.path.exists(model_path):
            st.warning(f"⚠️ Model `{selected_model_name}` not trained yet at `{model_path}`.")
            return

        model = load_model_artifact(model_path)

        with st.form("churn_prediction_form"):
            st.subheader("Customer Demographics & Subscription Inputs")

            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12)
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

            with c2:
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                device_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech_supp = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                stream_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])

            with c3:
                stream_mov = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ]
                )
                monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.35, step=1.0)
                total = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=round(monthly * tenure, 2), step=10.0)

            submitted = st.form_submit_button("🚀 PREDICT CHURN", use_container_width=True)

        if submitted:
            input_dict = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": backup,
                "DeviceProtection": device_prot,
                "TechSupport": tech_supp,
                "StreamingTV": stream_tv,
                "StreamingMovies": stream_mov,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
            }

            with st.spinner("Analyzing customer profile..."):
                res = predict.predict_single(input_dict, pipeline, model)

            st.markdown("---")
            st.subheader("🎯 Prediction Results")

            r1, r2, r3 = st.columns(3)

            with r1:
                if res["is_churn"]:
                    st.error(f"### Prediction\n**{res['prediction_text']}**")
                else:
                    st.success(f"### Prediction\n**{res['prediction_text']}**")

            with r2:
                st.metric("Churn Probability", f"{res['probability_percent']}%")

            with r3:
                risk = res["risk_level"]
                if risk == "High Risk":
                    st.error(f"### Risk Level\n🔴 **{risk}**")
                elif risk == "Medium Risk":
                    st.warning(f"### Risk Level\n🟡 **{risk}**")
                else:
                    st.success(f"### Risk Level\n🟢 **{risk}**")

    # PAGE 4: MODEL PERFORMANCE
    elif page == "Model Performance":
        st.title("⚡ Model Evaluation & Comparison")

        if metadata is None or "models" not in metadata:
            st.warning("⚠️ Model evaluation metadata not found. Train models with `python src/run_training.py`.")
            return

        models_eval = metadata["models"]

        table_rows = []
        model_names_map = {
            "logistic_regression": "Logistic Regression",
            "decision_tree": "Decision Tree",
            "random_forest": "Random Forest",
            "ann": "Artificial Neural Network (ANN)",
        }

        for k, v in models_eval.items():
            name = model_names_map.get(k, k.title())
            table_rows.append({
                "Model": name,
                "Accuracy": f"{v['accuracy']:.4f}",
                "Precision": f"{v['precision']:.4f}",
                "Recall": f"{v['recall']:.4f}",
                "F1 Score": f"{v['f1']:.4f}",
                "ROC-AUC": f"{v['roc_auc']:.4f}",
            })

        comp_df = pd.DataFrame(table_rows)
        st.subheader("1. Model Comparison Table")
        st.dataframe(comp_df, use_container_width=True)

        st.info("💡 **Best Model Selection Criteria:** Evaluation focuses on **F1-Score** and **ROC-AUC** rather than accuracy alone, ensuring high sensitivity in identifying churners while minimizing false alarms.")

        st.markdown("---")
        st.subheader("2. ROC Curves Comparison")

        fig, ax = plt.subplots(figsize=(8, 5))
        for k, v in models_eval.items():
            name = model_names_map.get(k, k.title())
            if "fpr" in v and "tpr" in v:
                ax.plot(v["fpr"], v["tpr"], label=f"{name} (AUC = {v['roc_auc']:.3f})")

        ax.plot([0, 1], [0, 1], "k--", label="Random Chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves Comparison", fontweight="bold")
        ax.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("---")
        st.subheader("3. Confusion Matrices")
        cols = st.columns(len(models_eval))

        for idx, (k, v) in enumerate(models_eval.items()):
            name = model_names_map.get(k, k.title())
            with cols[idx]:
                st.caption(f"**{name}**")
                cm = np.array(v["confusion_matrix"])
                fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm)
                ax_cm.set_xlabel("Predicted")
                ax_cm.set_ylabel("Actual")
                plt.tight_layout()
                st.pyplot(fig_cm)

        if "ann_history" in metadata:
            st.markdown("---")
            st.subheader("4. ANN Training vs Validation Curves")
            hist = metadata["ann_history"]

            fig_ann, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.plot(hist.get("loss", []), label="Train Loss")
            ax1.plot(hist.get("val_loss", []), label="Val Loss")
            ax1.set_title("Loss Curves")
            ax1.set_xlabel("Epochs")
            ax1.legend()

            ax2.plot(hist.get("accuracy", []), label="Train Accuracy")
            ax2.plot(hist.get("val_accuracy", []), label="Val Accuracy")
            ax2.set_title("Accuracy Curves")
            ax2.set_xlabel("Epochs")
            ax2.legend()

            plt.tight_layout()
            st.pyplot(fig_ann)

    # PAGE 5: ABOUT PROJECT
    elif page == "About Project":
        st.title("ℹ️ About Customer Churn Prediction System")
        st.markdown("""
        ### Project Architecture & Tech Stack
        This project demonstrates an end-to-end Data Science & Machine Learning engineering pipeline built with Python:
        
        - **Python Foundations & NumPy / Pandas**: Data loading, cleaning, feature transformation.
        - **Matplotlib & Seaborn**: Statistical visualizations and EDA.
        - **Scikit-Learn**: Imputation, OneHotEncoding, Scaling, Logistic Regression, Decision Tree, Random Forest classifiers.
        - **TensorFlow / Keras**: Artificial Neural Network (ANN) architecture with EarlyStopping.
        - **Streamlit**: Interactive user interface for inference and analytics dashboard.
        
        ---
        ### Preprocessing Pipeline & Data Leakage Prevention
        - **Imputation**: Median imputation for numerical features, mode for categorical features.
        - **Encoding**: Scikit-Learn `OneHotEncoder` for nominal categorical attributes.
        - **Scaling**: `StandardScaler` fitted **only** on training split (`X_train`) to strictly prevent data leakage.
        - **Stratified Split**: 80/20 train-test split maintaining class distribution proportions.
        
        ---
        ### Model Performance Summary
        Models are evaluated using **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**.
        """)


if __name__ == "__main__":
    main()

