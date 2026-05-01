# 💳 Credit Card Fraud Detection System

## 🚀 Overview

This project is an end-to-end Machine Learning system that detects fraudulent credit card transactions using imbalanced classification techniques. It simulates how banks and fintech companies identify suspicious activities in real time.

---

## 🎯 Problem Statement

Credit card fraud is rare but highly impactful. The dataset is extremely imbalanced, making it difficult to detect fraud accurately without increasing false alarms.

---

## 🧠 Solution Approach

* Performed data analysis and visualization
* Handled imbalanced data using **SMOTE**
* Trained machine learning models (Random Forest)
* Evaluated using **Precision, Recall, and Confusion Matrix**
* Built a **Streamlit web app** for real-time prediction

---

## ⚙️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Imbalanced-learn (SMOTE)
* Streamlit

---

## 📊 Dataset

* Source: Kaggle Credit Card Fraud Detection Dataset
* Features:

  * `Time`, `Amount`
  * `V1–V28` (PCA-transformed features)
  * `Class` (0 = Normal, 1 = Fraud)

---

## 🔍 Key Insights

* Dataset is highly imbalanced
* Recall is the most important metric
* Fraud detection requires minimizing false negatives

---

## 📈 Results

* Successfully detected fraudulent transactions
* Improved class balance using SMOTE
* Achieved strong recall for fraud detection

---

## 🖥️ Streamlit Web App

* Select a transaction from dataset
* Predict fraud in real time
* Displays result as:

  * ✅ Legitimate Transaction
  * 🚨 Fraudulent Transaction

---

## 📸 Screenshots

### 📊 Class Distribution

![Class Distribution](images/class_distribution.png)

### 💰 Amount Distribution

![Amount Distribution](images/amount_distribution.png)

### 🔥 Correlation Heatmap

![Correlation](images/correlation.png)

### 📉 Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### 🤖 Dashboard Output

![Dashboard](images/dashboard.png)

### 🌐 Streamlit App

![Streamlit UI](images/streamlit_ui.png)

---

## ▶️ How to Run

### 1️⃣ Clone Repository

```bash
git clone https://github.com/perumalachaitanya/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run ML Script

```bash
python main.py
```

### 4️⃣ Run Streamlit App

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── data/
├── models/
├── outputs/
├── images/
├── main.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 🧠 Learnings

* Handling imbalanced datasets
* Feature scaling and preprocessing
* Model evaluation beyond accuracy
* Building real-time ML applications

---

## 🔮 Future Improvements

* Deploy using cloud (AWS / Render)
* Add real-time API using FastAPI
* Improve model with XGBoost
* Add explainability (SHAP)

---

## 👨‍💻 Author

**Chaitanya**

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!


