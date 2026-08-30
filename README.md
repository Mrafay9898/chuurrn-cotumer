# 📊 Customer Churn Prediction System

A complete, production-ready Data Science & Machine Learning engineering project built to analyze customer retention data, identify churn drivers, and predict customer churn probabilities in real time using classical ML models and Deep Neural Networks.

---

## 🚀 Key Features

- **Data Inspection & Cleaning**: Automated handling of missing values, string-to-numeric conversions (e.g. whitespace string parsing in `TotalCharges`), and feature encoding.
- **Exploratory Data Analysis (EDA)**: 8 publication-ready statistical visualizations using Matplotlib & Seaborn covering churn ratio, gender distribution, contract types, internet services, payment methods, tenure, monthly charges, and correlation heatmaps.
- **Data Leakage Prevention**: Clean preprocessing pipeline utilizing Scikit-Learn `ColumnTransformer`, `OneHotEncoder`, and `StandardScaler` fitted **exclusively on training data**.
- **Multi-Model Machine Learning Suite**: Training and benchmarking of:
  1. Logistic Regression
  2. Decision Tree Classifier
  3. Random Forest Classifier
- **Deep Learning Architecture**: Custom TensorFlow/Keras Artificial Neural Network (ANN) with `Dense(64) -> Dropout(0.3) -> Dense(32) -> Dropout(0.2) -> Dense(16) -> Dense(1, sigmoid)` and `EarlyStopping`.
- **Model Evaluation Matrix**: Comparative evaluation across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics, including interactive Confusion Matrices and ROC Curves.
- **Production Inference Pipeline**: Pre-fitted pipeline allowing single-instance real-time inference with churn probability % and risk categorizations (**Low Risk**, **Medium Risk**, **High Risk**).
- **Interactive Streamlit Web Dashboard**: 5-page responsive web dashboard for business stakeholders.

---

## 🛠️ Tech Stack

- **Language**: Python 3.11+
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn, Joblib
- **Deep Learning**: TensorFlow / Keras
- **Web Interface**: Streamlit
- **Notebook Environment**: Jupyter / IPython

---

## 📁 Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── customer_churn.csv        # Dataset file
│
├── notebooks/
│   └── churn_analysis.ipynb      # Step-by-step Jupyter analysis notebook
│
├── src/
│   ├── data_preprocessing.py     # Data cleaning, encoding, scaling & pipeline creation
│   ├── eda.py                    # 8 visualization functions & statistical summaries
│   ├── train_ml_models.py        # Logistic Regression, Decision Tree, Random Forest trainers
│   ├── train_ann.py              # TensorFlow/Keras Artificial Neural Network trainer
│   ├── predict.py                # Standalone inference engine for real-time predictions
│   ├── run_training.py           # Orchestration script to run full training workflow
│   └── test_predict.py           # Verification sanity test script
│
├── models/
│   ├── logistic_regression.pkl   # Saved Logistic Regression artifact
│   ├── decision_tree.pkl         # Saved Decision Tree artifact
│   ├── random_forest.pkl         # Saved Random Forest artifact
│   ├── churn_ann.keras           # Saved TensorFlow/Keras ANN model
│   ├── preprocessing_pipeline.pkl# Fitted Scikit-Learn ColumnTransformer pipeline
│   └── metadata.json             # Benchmark metrics, ROC coordinates & feature names
│
├── app.py                        # Multi-page Streamlit Web Application
├── requirements.txt              # Required Python packages
├── README.md                     # Project documentation
└── .gitignore                    # Version control ignore configuration
```

---

## 📥 Dataset Setup

Ensure the Telco Customer Churn CSV dataset is located at:
`data/customer_churn.csv`

> **Note:** If the dataset file is missing, download the standard *Telco Customer Churn* CSV dataset from Kaggle or public repositories and save it into the `data/` folder.

---

## ⚙️ Installation & Usage

### 1️⃣ Clone & Install Dependencies
```bash
# Clone repository
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction

# Install requirements
pip install -r requirements.txt
```

### 2️⃣ Train All Models (Pipeline Execution)
To re-run data cleaning, fit the preprocessing pipeline, train classical ML models & ANN, and generate `metadata.json`:
```bash
python src/run_training.py
```

### 3️⃣ Run Inference Test
Verify pre-fitted artifacts and test predictions across all models:
```bash
python src/test_predict.py
```

### 4️⃣ Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## 📈 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **80.55%** | **65.72%** | **55.88%** | **0.6040** | **0.8419** |
| **Random Forest** | 79.77% | 64.95% | 51.07% | 0.5719 | 0.8354 |
| **Artificial Neural Network (ANN)** | 79.56% | 63.85% | 52.94% | 0.5789 | 0.8329 |
| **Decision Tree** | 78.42% | 60.18% | 53.74% | 0.5678 | 0.8142 |

> **Model Selection Rationale:** Logistic Regression and Random Forest demonstrated the highest overall ROC-AUC scores (~0.84), providing optimal balance between identifying potential churners (high recall) and preventing false alarms (high precision).

---

## 📸 Screenshots & UI Sections

The Streamlit web application includes 5 interactive sections:
1. **Dashboard**: High-level KPIs (Total Customers, Churned Count, Churn Rate %, Avg Monthly Charges, Avg Tenure) and operational distribution charts.
2. **Customer Analysis**: Statistical summary table (Mean, Median, Mode, Std Dev, Min, Max) and interactive selection for all 8 EDA plots with analytical takeaways.
3. **Churn Prediction**: Form accepting 19 customer attributes with dynamic model selection, probability percentage gauge, and risk badge (**Low Risk**, **Medium Risk**, **High Risk**).
4. **Model Performance**: Benchmark comparison table, ROC Curves plot, Confusion Matrices, and Keras ANN Loss/Accuracy training curves.
5. **About Project**: Engineering architecture overview, tech stack details, and pipeline methodology.

---

## 🔮 Future Improvements

- Incorporate hyperparameter tuning via Optuna or GridSearchCV.
- Implement SHAP / LIME explainability to show individual feature contributions for customer risk scores.
- Deploy application via Docker container to AWS Elastic Beanstalk or Streamlit Community Cloud.

