import pandas as pd
import numpy as np
import os

# Create folders if not exist (IMPORTANT FIX)
os.makedirs("images", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv('data/creditcard.csv')

print("✅ Dataset Loaded")
print(df.head())
print(df.info())
print(df.describe())

# ---------------- EDA ----------------
import matplotlib.pyplot as plt
import seaborn as sns

# Class distribution
plt.figure()
sns.countplot(x='Class', data=df)
plt.title("Fraud vs Normal Transactions")
plt.savefig("images/class_distribution.png")
plt.close()

# Amount distribution
plt.figure()
sns.histplot(df['Amount'], bins=50)
plt.title("Transaction Amount Distribution")
plt.savefig("images/amount_distribution.png")
plt.close()

# Correlation heatmap (FIX: use smaller data for speed)
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("images/correlation.png")
plt.close()

print("✅ EDA Completed")

# ---------------- PREPROCESSING ----------------
X = df.drop('Class', axis=1)
y = df['Class']

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---------------- SMOTE ----------------
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", np.bincount(y_train))
print("After SMOTE:", np.bincount(y_train_res))

# ---------------- MODEL TRAINING ----------------
from imblearn.over_sampling import SMOTE
from sklearn.utils import resample

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Reduce size
X_train_res, y_train_res = resample(
    X_train_res, y_train_res,
    n_samples=50000,
    random_state=42
)

print("Training size:", X_train_res.shape)

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
rf_model.fit(X_train_res, y_train_res)

print("✅ Model Trained Successfully")

from sklearn.metrics import classification_report, confusion_matrix

# Predictions
y_pred = rf_model.predict(X_test)

# Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.show()

def predict_transaction(model, scaler, sample):
    sample_scaled = scaler.transform([sample])
    prediction = model.predict(sample_scaled)[0]
    
    if prediction == 1:
        print("🚨 FRAUD DETECTED!")
    else:
        print("✅ NORMAL TRANSACTION")


sample = X.iloc[0].values
predict_transaction(rf_model, scaler, sample)


fraud_sample = X[y == 1].iloc[0].values
predict_transaction(rf_model, scaler, fraud_sample)

import joblib

# Save model
joblib.dump(rf_model, "models/fraud_model.pkl")

print("✅ Model saved in models/")

with open("outputs/report.txt", "w") as f:
    f.write(classification_report(y_test, y_pred))

print("✅ Report saved")

plt.figure()
df['Class'].value_counts().plot.pie(autopct='%1.2f%%')
plt.title("Fraud Distribution")
plt.savefig("images/fraud_pie_chart.png")
plt.close()