# 💳 Credit Card Fraud Detection

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions. Built using a real-world dataset of 284,807 transactions, this project covers the full ML workflow — from exploratory data analysis to model explainability and threshold optimization.

---

## 📊 Results

| Model | Precision | Recall | F1 Score | AUC-ROC |
|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.97 |
| XGBoost | 0.22 | 0.89 | 0.35 | 0.97 |
| **Random Forest** ✅ | **0.96** | **0.79** | **0.87** | **0.97** |

Random Forest was selected as the best model due to its strong precision — critical in fraud detection where false positives erode customer trust.

---

## 🗂️ Project Structure

```
fraud-detection-ml/
│
├── 01_EDA.ipynb               # Exploratory data analysis & visualizations
├── 02_EDA.ipynb               # Preprocessing, SMOTE, train/test split
├── 03_Modeling.ipynb          # Model training & comparison (LR, RF, XGBoost)
├── 04_SHAP.ipynb              # Feature importance with SHAP explainability
├── 05_Threshold_Tuning.ipynb  # Custom threshold optimization
└── Data/
    ├── best_model.pkl         # Saved Random Forest model
    └── model_info.pkl         # Model + optimal threshold (0.76)
```

---

## 🔑 Key Techniques

**Class Imbalance — SMOTE**
The dataset is severely imbalanced (only 0.17% fraud). Used SMOTE to synthetically oversample the minority class from 394 to 227,451 training examples, balancing the training set 50/50.

**Model Comparison**
Trained and evaluated three models — Logistic Regression (baseline), Random Forest, and XGBoost — comparing precision, recall, F1, and AUC-ROC.

**SHAP Explainability**
Used SHAP TreeExplainer to identify which features drive fraud predictions. Top predictors: V14, V12, V4, V17, V11.

**Threshold Tuning**
Instead of using the default 0.5 threshold, optimized the decision threshold to 0.76 using F1 score maximization — boosting precision to 96.25% while maintaining 78.57% recall.

---

## 📁 Dataset

This project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

- 284,807 transactions over 2 days
- 492 fraud cases (0.17% of total)
- Features V1–V28 are PCA-transformed for confidentiality
- `Amount` and `Time` are the only original features

> Download `creditcard.csv` from Kaggle and place it in the `Data/` folder to run the notebooks.

---

## 🛠️ Tech Stack

- **Python** — pandas, NumPy, scikit-learn, imbalanced-learn
- **Models** — Logistic Regression, Random Forest, XGBoost
- **Explainability** — SHAP
- **Visualization** — Matplotlib, Seaborn

---

## 👤 Author

Built by Radi Howlader
