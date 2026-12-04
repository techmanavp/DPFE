<div align="center">

<img src="Assets/banner.svg" alt="Customer Purchase Behavior Analyzer" width="100%"/>

<br/>

<a href="https://github.com/YOUR_GITHUB_USERNAME">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1200&color=6366F1&center=true&vCenter=true&width=700&lines=Clean+data+%E2%86%92+Smart+features+%E2%86%92+Better+models;CSV+%7C+JSON+%7C+SQL+%E2%80%94+one+unified+pipeline;Data+Preprocessing+%26+Feature+Engineering" alt="Typing SVG" />
</a>

**Developed by Manav Patel**

<br/>

![Python](https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/PANDAS-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NUMPY-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SCIPY-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/SCIKIT--LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/MATPLOTLIB-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/SEABORN-4C8CBF?style=for-the-badge)
![SQL](https://img.shields.io/badge/SQL-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Jupyter](https://img.shields.io/badge/JUPYTER-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![Data Science](https://img.shields.io/badge/Data_Science-7c3aed?style=flat-square)
![Data Analytics](https://img.shields.io/badge/Data_Analytics-2563eb?style=flat-square)
![Data Preprocessing](https://img.shields.io/badge/Data_Preprocessing-0ea5e9?style=flat-square)
![Feature Engineering](https://img.shields.io/badge/Feature_Engineering-6366f1?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-22c55e?style=flat-square)

</div>

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objective](#-project-objective)
- [Datasets](#-datasets)
- [Pipeline Workflow](#-pipeline-workflow)
- [Repository Structure](#-repository-structure)
- [Key Results](#-key-results)
- [Important Decisions & Why](#-important-decisions--why)
- [Visualizations](#-visualizations)
- [Author](#-author)

---

## 🔍 Project Overview

**Customer Purchase Behavior Analyzer** is an end-to-end **data preprocessing and feature engineering pipeline**. It reads customer, sales and product data that arrive in **three different formats**, audits and cleans them, handles outliers, transforms and scales the variables, builds behaviour features for every customer, and exports one **model-ready dataset**.

> Real-world data never arrives in a single tidy table. This project shows how to turn scattered CSV, JSON and SQL sources into something a machine-learning model can actually use.

## 🎯 Project Objective

Design a Python-based pipeline that analyses customer purchase behaviour using multi-format data sources and prepares a clean dataset for downstream analytics or machine-learning tasks.

## 🗂️ Datasets

| File | Format | Rows | Description |
|---|---|---:|---|
| `users.csv` | CSV | 200 | Customer demographics and registration date (`user_id`, `name`, `age`, `gender`, `city`, `registration_date`) |
| `sales.json` | JSON | 1000 | Daily transactions (`transaction_id`, `user_id`, `product_id`, `amount`, `payment_type`, `date`) |
| `inventory.sql` | SQL | 50 | Product catalogue (`product_id`, `product_name`, `category`, `price`, `stock`) |

## 🔄 Pipeline Workflow

```mermaid
flowchart LR
    A[users.csv] --> D
    B[sales.json] --> D
    C[inventory.sql] --> D
    D[1. Load & Audit] --> E[2. Clean<br/>impute / KNN / invalid values]
    E --> F[3. Outliers<br/>Z-score vs IQR / Winsorize]
    F --> G[4. Transform<br/>dates / encoding / binning / log-sqrt]
    G --> H[5. Scale<br/>Standard vs MinMax]
    H --> I[6. Construct Features<br/>spend / frequency / recency]
    I --> J[7. Merge & Report]
    J --> K[(final_cleaned_dataset.csv)]
    J --> L[8. Bonus EDA Report]
```

| # | Stage | What is done |
|:-:|---|---|
| 1 | **Data Understanding & Loading** | Load CSV / JSON / SQL, top-5 records, `info()`, data types, 18-point data-quality audit |
| 2 | **Data Cleaning** | `SimpleImputer` (mean) for numeric, most-frequent for categorical, **KNN Imputer** comparison, fix text / date formats, negative values, duplicates, orphan keys |
| 3 | **Outlier Handling** | **Z-score** and **IQR** compared, IQR chosen, outliers removed from `amount`, **Winsorization** for `age` |
| 4 | **Transformation** | Day / month / year, **label**, **one-hot**, **ordinal** encoding, **binning** (Low / Medium / High), **log** and **sqrt** |
| 5 | **Feature Scaling** | `StandardScaler` and `MinMaxScaler` with a summary-statistics comparison |
| 6 | **Feature Construction** | Average monthly spend, purchase frequency, days since last purchase, category-wise expenditure and more |
| 7 | **Final Dataset** | Merge everything, save CSV, generate the final report |
| 8 | **Bonus** | Automated EDA report (ydata-profiling, with a built-in fallback) |

## 📁 Repository Structure

```text
Final Practical/
│
├── 📂 Assets/
│   └── banner.svg                      
│
├── 📂 Data/
│   ├── 📂 raw/
│   │   ├── users.csv
│   │   ├── sales.json
│   │   └── inventory.sql
│   └── 📂 processed/
│       └── final_cleaned_dataset.csv   
│
├── 📂 Notebooks/
│   └── main.ipynb                      
│
├── 📂 Reports/              
│   ├── pipeline_report.json            
│   └── EDA_Profile_Report.html         
│
├── 📂 Visualization/                   
│
├── README.md
```

## 📊 Key Results

| Metric | Result |
|---|---|
| Transactions before → after cleaning | **1000 → 947** (53 outlier transactions removed) |
| Customers / Products | 200 / 50 (all kept) |
| Original columns retained | 14 |
| **New features created** | **94** |
| Final dataset size | **947 rows × 108 columns** |
| Missing values (before → after) | 0 → 0 *(imputers validated on simulated gaps)* |
| `amount` outliers, IQR (before → after re-scan) | 53 → 13 |
| `amount` outliers, Z-score (before → after) | 15 → 0 |
| `age` outliers, IQR (before → after) | 2 → 0 (winsorized) |

### Engineered customer features

| Feature | Meaning |
|---|---|
| `total_spend`, `avg_order_value` | How much a customer spends overall / per order |
| `avg_monthly_spend` | Spend per active month |
| `purchase_frequency`, `purchase_frequency_per_month` | How often they buy |
| `days_since_last_purchase` | Recency (reference date = last date in data + 1) |
| `tenure_days` | Days since registration |
| `spend_<category>` (×8) | Category-wise total expenditure |
| `spending_segment` | Low / Medium / High (equal-size groups by total spend) |
| `*_log`, `*_sqrt`, `*_std`, `*_minmax` | Transformed and scaled versions |

## 🧠 Important Decisions & Why

<details>
<summary><b>Why IQR instead of Z-score?</b></summary>

`amount` is strongly right-skewed (skewness 2.65). Z-score assumes a bell curve and its mean / std are inflated by the very outliers it tries to find, so it flagged only **15** points. IQR relies on quartiles and flagged **53**. IQR is the better fit.
</details>

<details>
<summary><b>Why Winsorization for age?</b></summary>

Age belongs to the customer. Deleting that row would delete a customer's whole purchase history, so the 2 extreme ages were capped at the nearest normal value instead.
</details>

<details>
<summary><b>Why is gender one-hot encoded, not label encoded?</b></summary>

`gender` has three values (Male / Female / Other), so it is not binary. The binary column used for label encoding is `payment_mode` (Cash vs Digital).
</details>

<details>
<summary><b>KNN Imputer vs Mean Imputer</b></summary>

The real data has no missing values, so 10 % of the numeric cells were hidden in a copy and imputed with both methods. Both performed similarly because the columns are nearly independent. KNN helps when features are correlated.
</details>

<details>
<summary><b>Data-quality findings worth reporting</b></summary>

* **189 of 1000 purchases (18.9 %)** are dated *before* the customer's registration date. They are kept and flagged with `purchased_before_registration`.
* `sales.amount` (median ≈ 56) is not related to catalogue `price` (median ≈ 2450), so it is treated as the amount actually paid.
</details>

## 🖼️ Visualizations

<table>
  <tr>
    <td align="center"><b>Outlier detection - amount</b><br/><img src="Visualization/02_outlier_detection_amount.png" width="100%"/></td>
    <td align="center"><b>Log / Sqrt transformation</b><br/><img src="Visualization/03_skew_transformations.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center"><b>Scaling comparison</b><br/><img src="Visualization/04_scaling_comparison.png" width="100%"/></td>
    <td align="center"><b>Category spend & payment mix</b><br/><img src="Visualization/05_category_and_payment.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><b>Monthly revenue & customer segments</b><br/><img src="Visualization/06_monthly_trend_and_segments.png" width="100%"/></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><b>Correlation heatmap</b><br/><img src="Visualization/07_correlation_heatmap.png" width="60%"/></td>
  </tr>
</table>



## 👨‍💻 Author

**Manav Patel**
📧 manavpatel.tech@gmail.com
🔗 [GitHub](https://github.com/techmanavp) 
</div>
