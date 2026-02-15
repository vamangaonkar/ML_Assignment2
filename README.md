# Assignment 2 – Classification Models Dashboard

## 👤 Student Information
- **Name:** Vaman Gaonkar
- **BITS ID:** 2025AA05907
- **Email:** 2025aa05907@wilp.bits-pilani.ac.in


## 🔗 Links
* **GitHub Repository:** https://github.com/vamangaonkar/ML_Assignment2.git
* **Live Streamlit App:** https://mlassignment2-9fuq237ds9cct9mgfmbaqp.streamlit.app/

---

## 📌 Problem Statement

The objective of this project is to implement, evaluate, and compare **six machine learning classification models** on a real-world dataset, and deploy an interactive web application for live model demonstration. The project covers the complete ML workflow – from data preprocessing and model training to evaluation, visualization, and cloud deployment.

**Goal:** Predict whether an individual's annual income exceeds **$50,000** based on census demographic features.

---

## 📊 Dataset Description

| Property | Details |
|----------|---------|
| **Dataset** | Adult Census Income |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/adult) • [OpenML (ID: 1590)](https://www.openml.org/d/1590) |
| **Task** | Binary Classification |
| **Target Variable** | Income level - `>50K` or `<=50K` |
| **Number of Instances** | 48,842 |
| **Number of Features** | 14 (6 numerical & 8 categorical) |
| **Class Distribution** | ~75% earn `<=50K`, ~25% earn `>50K` (imbalanced) |

---

## 📋 Feature Descriptions

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | age | Numerical | Age of the individual |
| 2 | workclass | Categorical | Type of employment (Private, Self-emp, Govt, etc.) |
| 3 | fnlwgt | Numerical | Final sampling weight assigned by Census Bureau |
| 4 | education | Categorical | Highest level of education attained |
| 5 | education-num | Numerical | Numeric code for education level |
| 6 | marital-status | Categorical | Marital status of the individual |
| 7 | occupation | Categorical | Type of occupation |
| 8 | relationship | Categorical | Relationship of the individual in the household |
| 9 | race | Categorical | Race of the individual |
|10 | sex | Categorical | Gender (Male/Female) |
|11 | capital-gain | Numerical | Capital gains recorded |
|12 | capital-loss | Numerical | Capital losses recorded |
|13 | hours-per-week | Numerical | Average hours worked per week |
|14 | native-country | Categorical | Country of origin |

---

## ⚙️ Preprocessing Steps
1. Missing values (represented as `?`) were removed  
2. Categorical features were label-encoded using `LabelEncoder`  
3. Numerical features were standardized using `StandardScaler`  
4. Data was split 80/20 (train/test) with stratification  

---

## 🧠 Models Used
- Logistic Regression  
- Decision Tree  
- K-Nearest Neighbors  
- Naive Bayes  
- Random Forest (Ensemble)  
- XGBoost (Ensemble)  

---

## 📊 Comparison Table

| ML Model Name            | Accuracy | AUC    | Precision | Recall | F1    | MCC   |
|--------------------------|----------|--------|-----------|--------|-------|-------|
| Logistic Regression      | 0.8296   | 0.8572 | 0.8192    | 0.8296 | 0.8142| 0.4819|
| Decision Tree            | 0.8588   | 0.9034 | 0.8536    | 0.8588 | 0.8548| 0.5947|
| K-Nearest Neighbors      | 0.8282   | 0.8591 | 0.8210    | 0.8282 | 0.8233| 0.5057|
| Naive Bayes              | 0.8044   | 0.8574 | 0.7883    | 0.8044 | 0.7774| 0.3808|
| Random Forest (Ensemble) | 0.8673   | 0.9207 | 0.8622    | 0.8673 | 0.8606| 0.6119|
| XGBoost (Ensemble)       | 0.8761   | 0.9305 | 0.8717    | 0.8761 | 0.8717| 0.6425|

---

## 🔎 Model Performance Observations

| Model | Observations |
|-------|--------------|
| **Logistic Regression** | **Accuracy:** 0.8296 (5th rank) | Strong **linear baseline** with solid performance. Fast to train and highly interpretable due to feature coefficients. However, achieves the lowest MCC (0.4819) among linear models, indicating limitations in capturing non-linear interactions between features. Well-suited for baseline comparisons. |
| **Decision Tree** | **Accuracy:** 0.8588 (3rd rank) | Excellent at capturing **non-linear decision boundaries** with 0.9034 AUC. The max_depth=10 constraint effectively prevents overfitting while maintaining expressiveness. MCC of 0.5947 shows good balance. However, single-tree models lack the robustness of ensembles and cannot compete with gradient boosted models. |
| **K-Nearest Neighbors** | **Accuracy:** 0.8282 (4th rank) | **Instance-based learner** with moderate performance (0.8591 AUC). Performance is sensitive to feature scaling and dimensionality; benefits from StandardScaler preprocessing. With k=7, achieves reasonable generalization but lacks explicit model learning. Computationally expensive during prediction on large datasets. |
| **Naive Bayes** | **Accuracy:** 0.8044 (Lowest) | **Lowest performance** (MCC: 0.3808) due to strong independence assumptions that are violated in this dataset. Despite quick training, the Gaussian NB struggles to model feature dependencies (e.g., relationship between education, occupation, hours-per-week). Serves as an effective sanity check baseline. |
| **Random Forest (Ensemble)** | **Accuracy:** 0.8673 (2nd rank) | **Strong ensemble method** leveraging bagging and feature randomization. Superior MCC (0.6119) and AUC (0.9207) demonstrate excellent balance and discrimination. Naturally handles feature importance ranking and is robust to noise/outliers. Slightly outperformed by XGBoost but far superior to single-model approaches. |
| **XGBoost (Ensemble)** | **Accuracy:** 0.8761 (🏆 Best) | **Best overall performance** achieving highest Accuracy (0.8761), AUC (0.9305), and MCC (0.6425). Gradient boosting with sequential error correction and built-in L1/L2 regularization excels at handling the imbalanced dataset (~3:1 class ratio). Superior generalization and feature importance analysis make it the production-recommended model. |

### **Key Insights from Results:**
- **Ensemble methods dominate:** XGBoost and Random Forest (87.61% & 86.73%) vastly outperform single-model approaches
- **Imbalanced dataset handled well:** AUC scores > 0.85 across all models indicate strong discrimination despite ~75-25 class imbalance
- **Linear vs. Non-linear:** Decision Tree (85.88%) outperforms Logistic Regression (82.96%), confirming non-linear relationships in features
- **MCC metric importance:** MCC (range: 0.38-0.64) better captures imbalanced classification performance than accuracy alone

---

## 📂 Project Structure

...
ML_Assignment_2/
├── app.py                      # Streamlit web application (main entry)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation (this file)
├── .gitignore                  # Git ignore rules
│
├── model/
│   ├── model_training.py       # Training script for all 6 models
│   ├── logistic_regression.pkl # Trained Logistic Regression model
│   ├── decision_tree.pkl       # Trained Decision Tree model
│   ├── k_nearest_neighbors.pkl # Trained KNN model
│   ├── naive_bayes.pkl         # Trained Naive Bayes model
│   ├── random_forest.pkl       # Trained Random Forest model
│   ├── xgboost.pkl             # Trained XGBoost model
│   ├── results.json            # Pre-computed evaluation metrics
│   ├── scaler.pkl              # StandardScaler object
│   ├── label_encoders.pkl      # Categorical feature encoders
│   ├── target_encoder.pkl      # Target label encoder
│   ├── feature_names.pkl       # Feature column names
│   ├── cat_cols.pkl            # Categorical column list
│   ├── num_cols.pkl            # Numerical column list
│
├── data/
│   ├── adult.csv               # Cached dataset (auto-downloaded)
│   ├── test_data.csv           # Preprocessed test data for upload
...

---



---

## ▶️ How to Run Locally

### Prerequisites
- Python 3.8 or higher  
- pip package manager  
- Internet connection (for first-time dataset download) 


![BITS Lab Screenshot](bits_lab_screenshot.png)

### Setup & Execution
```bash
# 1. Clone the repository
git clone https://github.com/vamangaonkar/ML_Assignment2.git
cd ML_Assignment_2

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train all models
python model/model_training.py

# 4. Launch the Streamlit app
streamlit run app.py
