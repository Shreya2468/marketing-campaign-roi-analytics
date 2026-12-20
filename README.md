# Marketing Campaign ROI & Causal Uplift Analytics

**Live Interactive App:** [Launch Marketing Campaign ROI & Uplift Simulator]https://marketing-campaign-roi-analytics-3ctnzvtcih5d2rsf2p9www.streamlit.app/

An end-to-end marketing analytics and decision-science project built on customer transaction, demographic, and campaign response data (`ifood_df.csv`). Goes beyond standard predictive modeling by integrating **RFM customer segmentation**, **probability calibration**, **SHAP explainability**, **profit-driven threshold optimization**, **Causal ML (Uplift Modeling / CATE)**, and an interactive **3-tab Streamlit Simulator**.

---

## Key Business Insights (EDA)
* **Revenue Concentration:** Wines (50.4%) and Meat Products (27.3%) generate **77.7%** of total revenue.
* **Household Spend Gap:** Zero-child households spend an average of **1,120.52**—**2.4x** more than 1-child households (473.28) and **4.5x** more than 2-child households (249.10).
* **Campaign Performance:** The latest campaign achieved a **15.39%** response rate, more than double earlier campaigns (1.29%–7.67%).

---

## Customer Segmentation & Marketing Playbook (RFM + K-Means, k = 4)

K-Means clustering on standardized RFM features (Silhouette Score: `0.392`) segmented the customer base into four actionable personas. **VIP Champions and At-Risk High Spenders represent just 44.4% of customers but generate 86.2% of total revenue.**

| Persona | Customer Share | Revenue Share | Key Characteristics | Campaign Response Rate | Practical Marketing Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VIP Champions** *(Cluster 1)* | **21.1%** *(427)* | **41.3%** | High income (~70K), highest spend (1,188), very recent buyers (22.8 days), high frequency (19.7 purchases), fewest children (0.58). | **29.51%** | **Retain & Upsell (No Heavy Discounting):** Protect margins with VIP early access to premium Wine & Meat launches, invite-only loyalty tiers, and curated catalog bundles. |
| **At-Risk High Spenders** *(Cluster 0)* | **23.3%** *(470)* | **44.9%** | High income (~69K), high spend (1,174), frequent historical buyers (19.2 purchases), but lapsed (73.4 days since last purchase). | **15.32%** | **High-Priority Win-Back:** Biggest churn risk threatening nearly half of revenue. Trigger personalized "We miss you" campaigns with time-bound vouchers on Wines/Meat via Web & Catalog. |
| **Recent Budget Families** *(Cluster 2)* | **27.7%** *(559)* | **7.0%** | Lower income (~37K), low spend (155), recent buyers (23.6 days), low frequency (7.1 purchases), larger households (1.20 children). | **15.74%** | **Basket-Size Expansion (Cross-Sell):** Active buyers with small baskets. Push value-oriented family combos, threshold discounts (e.g., 10% off orders above ₹1,500), and automated web/app push notifications. |
| **Dormant Low-Value** *(Cluster 3)* | **28.0%** *(565)* | **6.7%** | Lower income (~37K), lowest spend (146), lapsed (73.3 days), low frequency (7.0 purchases), largest households (1.28 children). | **4.42%** | **Cost Suppression (Stop Paid Ads):** Cut paid direct-marketing spend. Shift to zero-marginal-cost automated email drips and only re-engage on organic web visits. |

---

## Predictive Propensity Modeling, Calibration & Profit Optimization

* **Model Selection (5-Fold Stratified CV):** Logistic Regression achieved the strongest generalization (**0.8779 CV ROC-AUC**, ±0.0172), outperforming XGBoost (0.8611) and Random Forest (0.8546).
* **Probability Calibration:** Applied Sigmoid calibration (`CalibratedClassifierCV`), slashing the **Brier Score by 31%** (`0.1277` → `0.0880`) while maintaining **0.8882 test ROC-AUC**—ensuring reliable probabilities for financial optimization.
* **Explainable AI (SHAP):** Used `LinearExplainer` Beeswarm and Waterfall plots to quantify global and customer-level conversion drivers (Recency, tenure, prior campaign engagement, and catalog/web activity vs. in-store shopping).
* **Profit-Driven Threshold Optimization:** Modeled campaign unit economics (₹250 contact cost, ₹2,000 conversion profit) to solve for the profit-maximizing cutoff (`0.09`):
  * **Mass Marketing (100% targeted):** ₹1,01,250 cost | ₹22,750 Net Profit (22.5% ROI)
  * **Default 0.50 Cutoff (7.4% targeted):** ₹7,500 cost | ₹36,500 Net Profit (486.7% ROI)
  * **Profit-Optimized 0.09 Cutoff (41.0% targeted):** ₹41,500 cost | **₹72,500 Net Profit** (174.7% ROI) — **3.2x higher profit** than mass marketing with **59% lower spend**.

---

## Causal ML: Uplift Modeling (CATE)

Standard propensity models target anyone likely to buy—wasting budget on *Sure Things* who would convert anyway. To isolate **incremental campaign impact**, I built an observational **Causal Uplift Model**:

* **Methodology:** Implemented a **T-Learner with Inverse Propensity Weighting (IPW)** to adjust for confounders (income, recency, tenure, household size) and estimate individual Conditional Average Treatment Effects: $\text{Uplift}(x) = P(Y=1 \mid T=1, X) - P(Y=1 \mid T=0, X)$.
* **Uplift Quadrants (Test Set, n = 405):**
  * **Persuadables (233 customers):** +34.3% average uplift — primary target group.
  * **Lost Causes (170 customers):** +3.3% average uplift (Q1 observed lift: 0.0%) — skip to save budget.
  * **Sleeping Dogs (2 customers):** -4.8% average uplift — suppress to avoid negative impact.
* **Incremental Business Impact:** Targeting only **Persuadables** (57.5% of customers) generates **₹1,01,362** in incremental net profit vs. **₹69,279** for mass targeting—a **+46.3% profit lift** while cutting outreach volume by **42.5%** and retaining **93.6%** of all incremental conversions.

---

## Interactive 3-Tab Streamlit App

The deployed app (`app.py`) includes:
1. **Propensity ROI Simulator:** Adjust contact cost, conversion profit, and threshold to simulate net profit, ROI, and export targeted customer lists.
2. **Causal Uplift Targeting (CATE):** Compare Persuadables-only vs. mass targeting on incremental net profit and download the Persuadables list.
3. **Customer Persona Playbook:** Interactive reference of the 4 K-Means personas and recommended marketing strategies.

Run locally:
```bash
pip install -r requirements.txt
python -m streamlit run app.py