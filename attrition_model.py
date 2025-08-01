# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Create synthetic HR attrition dataset
data = {
    'Age': [35, 28, 45, 30, 40, 25, 50, 29, 31, 39],
    'Department': ['Sales', 'HR', 'R&D', 'Sales', 'R&D', 'HR', 'Sales', 'R&D', 'HR', 'Sales'],
    'MonthlyIncome': [5000, 3000, 7000, 4800, 6200, 3100, 8000, 4500, 3500, 5600],
    'DistanceFromHome': [10, 3, 25, 7, 15, 2, 30, 12, 5, 20],
    'JobRole': ['Manager', 'Executive', 'Scientist', 'Executive', 'Scientist', 'Executive', 'Manager', 'Scientist', 'Executive', 'Manager'],
    'OverTime': ['Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes'],
    'Attrition': ['Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No', 'No']
}

df = pd.DataFrame(data)

# Encode categorical variables
le = LabelEncoder()
for column in df.select_dtypes(include='object').columns:
    df[column] = le.fit_transform(df[column])

# Features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\n=== Confusion Matrix ===\n", confusion_matrix(y_test, y_pred))
print("\n=== Classification Report ===\n", classification_report(y_test, y_pred))
print("=== Accuracy Score: {:.2f}% ===".format(accuracy_score(y_test, y_pred) * 100))

# Feature importance
importances = model.feature_importances_
feat_names = X.columns
feat_imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values(by="Importance", ascending=False)

# Plot
plt.figure(figsize=(10,6))
sns.barplot(x="Importance", y="Feature", data=feat_imp_df.head(10))
plt.title("Top Features for Predicting Attrition")
plt.tight_layout()
plt.show()
