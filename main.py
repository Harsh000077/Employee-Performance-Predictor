# ==============================
# Employee Performance Predictor
# ==============================

# Import libraries
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import joblib

# ==============================
# STEP 0: CREATE FOLDERS (AUTO)
# ==============================
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# ==============================
# STEP 1: CREATE DATASET
# ==============================
np.random.seed(42)
n = 500

data = pd.DataFrame({
    'Age': np.random.randint(22, 60, n),
    'Experience': np.random.randint(1, 20, n),
    'Salary': np.random.randint(20000, 120000, n),
    'Training_Hours': np.random.randint(10, 100, n),
    'Projects': np.random.randint(1, 15, n),
    'Attendance': np.random.randint(60, 100, n),
    'Department': np.random.choice(['HR', 'IT', 'Sales'], n)
})

# Performance Calculation (Simulation)
data['Performance'] = (
    data['Experience'] * 0.3 +
    data['Training_Hours'] * 0.2 +
    data['Projects'] * 0.3 +
    data['Attendance'] * 0.2
)

# Convert to categories
data['Performance'] = pd.cut(
    data['Performance'],
    bins=3,
    labels=['Low', 'Medium', 'High']
)

print("✅ Dataset Created:\n")
print(data.head())

# Save dataset
data.to_csv("data/employee_data.csv", index=False)
print("\n✅ Dataset saved in data/ folder")

# ==============================
# STEP 2: PREPROCESSING
# ==============================
le = LabelEncoder()

data['Department'] = le.fit_transform(data['Department'])
data['Performance'] = le.fit_transform(data['Performance'])

# Split data
X = data.drop('Performance', axis=1)
y = data['Performance']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# STEP 3: MODEL TRAINING
# ==============================
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/performance_model.pkl")
print("✅ Model saved in models/ folder")

# ==============================
# STEP 4: PREDICTION
# ==============================
y_pred = model.predict(X_test)

# ==============================
# STEP 5: EVALUATION
# ==============================
acc = accuracy_score(y_test, y_pred)
print("\n🎯 Model Accuracy:", acc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")

# Save graph
plt.savefig("images/confusion_matrix.png")
print("✅ Graph saved in images/ folder")

plt.show()

# ==============================
# STEP 6: SAMPLE PREDICTION
# ==============================
sample = X_test.iloc[0:1]
prediction = model.predict(sample)

print("\n🔍 Sample Prediction:", prediction)