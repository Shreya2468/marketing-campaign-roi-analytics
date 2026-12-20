# Marketing Campaign ROI Optimization & Customer Segmentation

An end-to-end marketing analytics and decision-science project built on customer transaction, demographic, and campaign response data (`ifood_df.csv`). Goes beyond standard predictive modeling by integrating **probability calibration**, **SHAP explainability**, **profit-driven threshold optimization**, and an interactive **Streamlit ROI Simulator**.

## Key Business Insights (EDA)
* **Revenue Concentration:** Wines (50.4%) and Meat Products (27.3%) drive **77.7%** of total revenue.
* **Household Spend Gap:** Zero-child households spend an average of **1,120.52**—**2.4x** more than 1-child households and **4.5x** more than 2-child households.
* **Customer Segmentation (RFM + K-Means, k = 4):** Identified 4 distinct personas (Silhouette Score: `0.392`). **VIP Champions** (21.1% of customers) respond at **29.51%**, nearly **6.7x** the rate of **Dormant Low-Value** customers (4.42%).

## Advanced Modeling & Decision Science
* **Model Selection (5-Fold Stratified CV):** Logistic Regression achieved the highest generalization (**0.8779 CV ROC-AUC**, ±0.0172), outperforming XGBoost (0.8611) and Random Forest (0.8546).
* **Probability Calibration:** Applied Sigmoid calibration (`CalibratedClassifierCV`), reducing the **Brier Score by 31%** (`0.1277` → `0.0880`) while maintaining **0.8882 test ROC-AUC**—ensuring reliable probabilities for financial decision-making.
* **Explainable AI (SHAP):** Used `LinearExplainer` Beeswarm and Waterfall plots to quantify global and customer-level conversion drivers (Recency, tenure, prior campaign engagement, and catalog/web activity vs. in-store shopping).
* **Profit-Driven Threshold Optimization:** Modeled campaign unit economics (₹250 contact cost, ₹2,000 conversion profit) to find the profit-maximizing cutoff (`0.09`):
  * **Mass Marketing (100% targeted):** ₹1,01,250 cost | ₹22,750 Net Profit (22.5% ROI)
  * **Default 0.50 Cutoff (7.4% targeted):** ₹7,500 cost | ₹36,500 Net Profit (486.7% ROI)
  * **Profit-Optimized 0.09 Cutoff (41.0% targeted):** ₹41,500 cost | **₹72,500 Net Profit** (174.7% ROI) — **3.2x higher profit** than mass marketing with **59% lower spend**.

## Interactive Streamlit App
Run the ROI & Targeting Simulator locally:
```bash
pip install -r requirements.txt
python -m streamlit run app.py