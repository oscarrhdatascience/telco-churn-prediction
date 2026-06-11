# Telco Customer Churn Prediction

A production-style machine learning project that predicts customer churn 
for a telecommunications company. Built to demonstrate a complete 
Data Science pipeline: from raw data to business-oriented model evaluation.

---

## Business Context

Customer churn is one of the most costly problems in the telecom industry. 
Acquiring a new customer costs 5-10x more than retaining an existing one. 
This project builds a churn propensity model that identifies at-risk customers 
before they leave, enabling targeted retention campaigns.

**Business impact of this model:**
- Baseline cost (no model, assume nobody churns): EUR 75,000
- Model cost (false positives + false negatives): EUR 18,590
- **Cost savings: EUR 56,210 (75.1% reduction)**

---

## Project Structure
```
telco-churn-prediction/
│
├── data/
│   └──  raw/               # Dataset (not tracked by git)
├── notebooks/
│   ├──  01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_modeling.ipynb      # Model training and evaluation
│   └── 03_shap_interpretability.ipynb  # SHAP explainability
├── src/
│   ├── preprocessing.py       # Data loading and encoding
│   ├── features.py            # Feature engineering
│   └── evaluate.py            # ML and business metrics
├── reports/                   # Generated charts and plots
├── models/                    # Saved model (not tracked by git)
└── requirements.txt
```
---

## Dataset

**Source:** [Telco Customer Churn — IBM Sample Data](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
**Size:** 7,032 customers × 21 features (after cleaning)  
**Target:** `Churn` — whether the customer left in the last month  
**Class balance:** 73.4% stayed / 26.6% churned  

---

## Methodology

### 1. Exploratory Data Analysis
Key findings from `01_eda.ipynb`:
- Month-to-month customers churn at **42.7%** vs 2.8% for two-year contracts
- Fiber optic internet customers churn at **41.9%**
- Electronic check payment method shows the highest churn rate: **45.3%**
- Customers in their first 12 months churn at **47.7%**

### 2. Feature Engineering
Four derived features created in `src/features.py`:

| Feature | Description | Churn correlation |
|---|---|---|
| `is_new_customer` | tenure ≤ 12 months | +0.320 |
| `monthly_to_total_ratio` | MonthlyCharges / TotalCharges | +0.322 |
| `charges_per_tenure` | TotalCharges / tenure | +0.071 |
| `has_multiple_services` | count of active add-on services | −0.070 |

### 3. Model: XGBoost Classifier

**Hyperparameter tuning:** GridSearchCV (5-fold CV, 160 combinations)  
**Best parameters:**
```python
{
    'colsample_bytree': 0.8,
    'learning_rate': 0.05,
    'max_depth': 3,
    'n_estimators': 200,
    'subsample': 0.8
}
```

### 4. Evaluation

| Metric | Baseline model | Final model |
|---|---|---|
| ROC-AUC | 0.834 | 0.835 |
| F1-score (churn) | 0.617 | 0.611 |
| Business cost savings | 74.6% | **75.1%** |

> ROC-AUC is the primary metric. F1 reflects the precision-recall 
> trade-off at threshold 0.5 — adjustable depending on business priorities.

### 5. SHAP Interpretability

Top predictors by mean absolute SHAP value:

| Rank | Feature | Direction |
|---|---|---|
| 1 | Contract_Two year | ↓ Churn risk |
| 2 | monthly_to_total_ratio | ↑ Churn risk (high ratio = new customer) |
| 3 | InternetService_Fiber optic | ↑ Churn risk |
| 4 | Contract_One year | ↓ Churn risk |
| 5 | tenure | ↓ Churn risk (longer = safer) |

Note: `monthly_to_total_ratio` is a **derived feature** — it does not exist 
in the original dataset. It ranks 2nd by SHAP, demonstrating the value 
of domain-informed feature engineering.

---

## Key Visualizations

### ROC and Precision-Recall Curves
![ROC and PR Curves](reports/roc_pr_curves.png)

### SHAP Summary Plot
![SHAP Beeswarm](reports/shap_beeswarm.png)

### SHAP Force Plot — Highest Risk Customer
![Force Plot](reports/shap_force_plot.png)

> Customer profile: 1-month tenure, fiber optic, month-to-month contract,  
> electronic check payment. Predicted churn probability: **0.954**

---

## Business Recommendations

| Churn Driver | Business Action |
|---|---|
| Month-to-month contract | Offer annual contract discount at month 3 |
| Fiber optic + short tenure | Proactive quality check call at month 6 |
| Single service only | Bundle offer to increase switching cost |
| Electronic check payment | Migrate to auto-pay with incentive |
| First 12 months | Structured onboarding and loyalty program |

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/oscarrhdatascience/telco-churn-prediction.git
cd telco-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset
# Place WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/
# Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# 4. Run notebooks in order
jupyter notebook
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-orange)
![SHAP](https://img.shields.io/badge/SHAP-0.51-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-red)

---

## Author

**Oscar** — Data Science student at UNIR  
[GitHub](https://github.com/oscarrhdatascience)
