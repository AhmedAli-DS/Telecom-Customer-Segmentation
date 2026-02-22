# Telecom Customer Segmentation

## Project Overview
This project segments customers of a telecom company using **unsupervised learning (K-Means clustering)**. 
The dataset contains customer demographics, account information, and service usage details.  
The goal is to identify meaningful customer groups for business insights, such as:

- High-value customers  
- Loyal long-term users  
- New or at-risk customers  

---

## Dataset
- Source: [Kaggle – Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)  
- Rows: 7,043 customers  
- Columns: 21 features including demographics, services, and billing info  

**Columns used in clustering:**  
- Numeric: `tenure`, `MonthlyCharges`, `TotalCharges`  
- Binary: `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`  
- Categorical: all other service-related features converted to one-hot encoded columns  

---

## Project Steps

1. **Data Cleaning & Preprocessing**
   - Handle missing values (`TotalCharges`)  
   - Map binary columns to 0/1  
   - One-hot encode categorical variables  

2. **Feature Scaling**
   - Standardized all numeric features using `StandardScaler`  

3. **K-Means Clustering**
   - Applied K-Means to segment customers  
   - Used **Elbow Method** to determine optimal number of clusters  

4. **Cluster Analysis**
   - Added cluster labels to dataset  
   - Calculated average values per cluster to interpret customer types  

5. **Dimensionality Reduction & Visualization**
   - Reduced features to 2 dimensions using **PCA**  
   - Visualized clusters using scatter plots  

---

## Libraries Used

```text
pandas
numpy
matplotlib
seaborn
scikit-learn