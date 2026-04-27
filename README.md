# 🏠 House Price Prediction using Machine Learning

## 📌 Overview

This project predicts house prices based on various features such as area, number of rooms, location, and amenities. It uses a complete **end-to-end Machine Learning pipeline** including data preprocessing, feature engineering, model training, and deployment using Streamlit.

---

## 🚀 Features

* End-to-end ML pipeline (data → model → prediction)
* Feature engineering (price per sqft, sqft per bedroom)
* Location grouping to handle rare categories
* Hyperparameter tuning using RandomizedSearchCV
* Model explainability using SHAP (optional)
* Interactive web app using Streamlit

---

## 🛠️ Tech Stack

* **Programming:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn, Joblib
* **ML Model:** Random Forest Regressor
* **Visualization:** Matplotlib, SHAP
* **Deployment:** Streamlit

---

## 📊 Dataset

The dataset contains features like:

* Area (sqft)
* Number of floors
* Bedrooms, bathrooms, balconies
* Location
* Garden availability
* Price (target variable)

---

## ⚙️ Project Workflow

### 1. Data Preprocessing

* Handled missing values
* Removed duplicates
* Converted data types
* Cleaned categorical features

### 2. Feature Engineering

* `price_per_sqft`
* `sqft_per_bed`
* Grouped rare locations
* Converted categorical features into numerical

### 3. Model Training

* Used **Random Forest Regressor**
* Applied **log transformation** on target variable
* Performed **RandomizedSearchCV** for tuning

### 4. Model Evaluation

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score

---

## 📈 Results

* Achieved strong performance with optimized Random Forest model
* Improved prediction accuracy using feature engineering

---

## 💻 Demo

👉 Check demo outputs in this repository:
📌 [View Demo Screenshots](./README.md)

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YanumulaHarshaVardhan/Human-Pose-Estimation-Using-Machine-Learning
cd your-repo-name
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run training pipeline

```bash
python full_house_pipeline.py
```

### 4. Run Streamlit app

```bash
streamlit run models/streamlit_app.py
```

---

## 📁 Project Structure

```
├── data/
├── models/
│   ├── house_price_pipeline.joblib
│   ├── metadata.json
│   └── streamlit_app.py
├── full_house_pipeline.py
├── requirements.txt
└── README.md
```

---

## ⚠️ Note

* The model uses **log transformation**, so predictions are converted back using exponential transformation.
* Make sure dataset path is correctly set before running.

---

## 👨‍💻 Author

**Harsha Vardhan Yanumula**

* GitHub: https://github.com/YanumulaHarshaVardhan
* LinkedIn: https://www.linkedin.com/in/harsha-yanumula-9bbb57290

---

## ⭐ Acknowledgements

* Scikit-learn documentation
* Open-source ML community
