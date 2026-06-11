import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# Load Dataset
df = pd.read_csv("advertising.csv")

# Dataset Preview
print("\n===== DATASET PREVIEW =====")
print(df.head())

# Column Names
print("\n===== COLUMNS =====")
print(df.columns)

# Dataset Information
print("\n===== DATASET INFO =====")
df.info()

# Statistical Summary
print("\n===== DATASET DESCRIPTION =====")
print(df.describe())

# Missing Values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("screenshots/correlation_heatmap.png")
plt.close()

# Features and Target
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE :", mae)
print("MSE :", mse)
print("R2 Score :", r2)

# Model Details
print("\n===== MODEL DETAILS =====")
print("Intercept :", model.intercept_)
print("Coefficients :", model.coef_)

# Actual vs Predicted Graph
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig("screenshots/actual_vs_predicted.png")
plt.close()

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

plt.figure(figsize=(6, 4))
plt.bar(importance["Feature"], importance["Coefficient"])
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Coefficient")
plt.tight_layout()
plt.savefig("screenshots/feature_importance.png")
plt.close()

# Sample Predictions
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\n===== SAMPLE PREDICTIONS =====")
print(results.head(10))

print("\nProject Completed Successfully!")
print("Check screenshots folder for graphs.")