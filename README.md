# Credit Scoring Model

## 📌 Objective
The goal of this project is to predict an individual's creditworthiness and determine whether a borrower is likely to default on a loan. By leveraging past financial data, the model helps financial institutions make data-driven lending decisions and minimize credit risk.

---

## 🛠️ Approach & Workflow

1. **Exploratory Data Analysis (EDA):** Analyzed feature distributions, checked for missing values, and visualized correlations between financial attributes.
2. **Feature Engineering:** Processed financial history data (such as income, outstanding debts, and payment history) to create meaningful inputs for the models.
3. **Model Development:** Trained and compared multiple classification algorithms:
   * Logistic Regression
   * Decision Trees
   * Random Forest
4. **Model Evaluation:** Assessed performance using robust data science metrics to ensure the model balances precision and recall effectively.

---

## 📊 Key Features & Dataset
The dataset incorporates critical financial indicators, including:
* **Income Levels**
* **Existing Debts & Liabilities**
* **Payment History & Credit Utilization**

---

## 📈 Evaluation Metrics
To measure the model's accuracy and reliability, the following metrics were evaluated:
* **Precision & Recall** (Crucial for balancing false positives and false negatives in credit risk)
* **F1-Score**
* **ROC-AUC Score** (To evaluate the classifier's distinguishing ability)

---

## 📁 Project Structure & Visualizations
The repository includes comprehensive visual insights generated during the pipeline:
* `01_eda_distributions.png` & `02_correlation_matrix.png` – Data understanding and correlation insights.
* `03_metrics_comparison.png` & `04_roc_curves.png` – Model performance comparison.
* `05_confusion_matrices.png` – Detailed look at prediction errors.
* `06_feature_importance.png` – Highlights which financial factors impact credit scores the most.
* `07_cross_validation.png` – Ensures model stability across different data splits.

---

## 🚀 How to Run the Project
1. Clone the repository:
```bash
   git clone [https://github.com/leqaa7/credit-scoring-model.git](https://github.com/leqaa7/credit-scoring-model.git)
