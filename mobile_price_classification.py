# ============================================================
# Project 2: Mobile Price Range Classification Using AI
# Classification Algorithm: Random Forest Classifier
# ============================================================

# ==========================
# Import Libraries
# ==========================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# ==========================
# STEP 1: Load Dataset
# ==========================

print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

df = pd.read_csv("data/train.csv")

print("\nFirst 5 Rows:\n")
print(df.head())

# ==========================
# STEP 2: Understand Dataset
# ==========================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ==========================
# STEP 3: Features and Target
# ==========================

X = df.drop("price_range", axis=1)
y = df["price_range"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================
# STEP 4: Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# ==========================
# STEP 5: Build Classification Model
# ==========================

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1
)

# ==========================
# STEP 6: Train Model
# ==========================

print("\nTraining Model...")

model.fit(X_train, y_train)

# ==========================
# STEP 7: Make Predictions
# ==========================

print("\nMaking Predictions...")

y_pred = model.predict(X_test)

# ==========================
# STEP 8: Accuracy Score
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy Score:")
print(f"{accuracy * 100:.2f}%")

# ==========================
# STEP 9: F1 Score
# ==========================

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\nF1 Score:")
print(round(f1, 4))

# ==========================
# STEP 10: Confusion Matrix
# ==========================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# ==========================
# STEP 11: Classification Report
# ==========================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# ==========================
# STEP 12: Visualize Confusion Matrix
# ==========================

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()

print("\nProject Completed Successfully!")