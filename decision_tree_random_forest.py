# TASK 5: DECISION TREES AND RANDOM FORESTS

# Step 1: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Step 2: Load dataset

data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

# Step 3: Display dataset information

print("DATASET INFORMATION")

print("Dataset Shape:", X.shape)

print("\nFirst Five Rows:")
print(X.head())

print("\nTarget Names:")
print(data.target_names)

print("\nMissing Values:")
print(X.isnull().sum().sum())

# Step 4: Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING DATA")

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Step 7: Train Decision Tree Classifier

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# Train model
dt_model.fit(X_train, y_train)

# Make predictions
dt_predictions = dt_model.predict(X_test)

# Calculate accuracy
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nDECISION TREE RESULTS")
print("Decision Tree Accuracy:", dt_accuracy)

# Step 8: Visualize Decision Tree

plt.figure(figsize=(20, 10))

plot_tree(
    dt_model,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree Visualization")

plt.savefig(
    "outputs/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Step 9: Overfitting Analysis

depths = [1, 2, 3, 4, 5, 10, 15, None]

train_accuracies = []
test_accuracies = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_accuracies.append(
        accuracy_score(y_train, train_pred)
    )

    test_accuracies.append(
        accuracy_score(y_test, test_pred)
    )

print("\nOVERFITTING ANALYSIS")

for i, depth in enumerate(depths):
    print(
        "Depth:", depth,
        "Training Accuracy:", train_accuracies[i],
        "Testing Accuracy:", test_accuracies[i]
    )

    # Step 10: Overfitting Analysis Graph

plt.figure(figsize=(10, 6))

depth_labels = [str(d) for d in depths]

plt.plot(
    depth_labels,
    train_accuracies,
    marker='o',
    label='Training Accuracy'
)

plt.plot(
    depth_labels,
    test_accuracies,
    marker='s',
    label='Testing Accuracy'
)

plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting Analysis")

plt.legend()
plt.grid(True)

plt.savefig(
    "outputs/overfitting_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nOverfitting graph saved successfully!")

# Step 11: Train Random Forest Classifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Calculate accuracy
rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("\nRANDOM FOREST RESULTS")
print("Random Forest Accuracy:", rf_accuracy)

# Step 12: Feature Importance

importances = rf_model.feature_importances_

feature_names = data.feature_names

feature_importance = pd.Series(
    importances, index=feature_names
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE")
print(feature_importance)

plt.figure(figsize=(10, 6))
feature_importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importances")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.show()

# Step 13: Cross Validation

cv_scores = cross_val_score(
    rf_model, X_train, y_train, cv=5
)

print("\nCROSS VALIDATION RESULTS")
print("CV Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())