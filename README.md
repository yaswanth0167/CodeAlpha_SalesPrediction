# Sales Prediction using Python

## Project Description

This project predicts product sales based on advertising expenditures across different media channels such as TV, Radio, and Newspaper using Machine Learning. A Linear Regression model is trained to analyze the relationship between advertising budgets and sales performance.

The main objective is to help businesses understand the impact of advertising on sales and make better marketing decisions.

---

## Objectives

- Analyze advertising data.
- Perform data preprocessing and exploration.
- Visualize relationships between advertising channels and sales.
- Build a Linear Regression model.
- Predict sales based on advertising budgets.
- Evaluate model performance using machine learning metrics.

---

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## Dataset

The dataset contains advertising expenditure across different media channels and corresponding sales values.

### Features

- TV
- Radio
- Newspaper

### Target Variable

- Sales

---

## Project Workflow

### Step 1: Data Collection
Loaded the advertising dataset using Pandas.

### Step 2: Data Exploration
- Displayed dataset preview
- Checked dataset information
- Generated statistical summary
- Checked for missing values

### Step 3: Data Visualization
Created a correlation heatmap to understand relationships among variables.

### Step 4: Data Preparation
Separated features and target variable.

### Step 5: Model Training
Used Linear Regression to train the machine learning model.

### Step 6: Prediction
Predicted sales values using test data.

### Step 7: Model Evaluation
Evaluated model performance using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

### Step 8: Feature Importance Analysis
Analyzed the impact of each advertising channel on sales prediction.

---

## Results

The Linear Regression model successfully predicts sales based on advertising expenditure.

### Performance Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

A high R² Score indicates that the model performs well in predicting sales.

---

## Visualizations

### Correlation Heatmap
Shows relationships among advertising channels and sales.

### Actual vs Predicted Sales
Compares actual sales values with predicted sales values.

### Feature Importance
Displays the contribution of each advertising channel to sales prediction.

---

## Project Structure

CodeAlpha_SalesPrediction/

├── advertising.csv

├── sales_prediction.py

├── README.md

├── requirements.txt

└── screenshots/

    ├── correlation_heatmap.png
    
    ├── actual_vs_predicted.png
    
    └── feature_importance.png

---

## Installation

Install required libraries using:

pip install pandas matplotlib seaborn scikit-learn

---

## Run the Project

python sales_prediction.py

---

## Business Insights

- TV advertising has the highest impact on sales.
- Radio advertising positively influences sales.
- Newspaper advertising has less influence compared to TV and Radio.
- Optimizing advertising budgets can improve sales performance.

---

## Future Enhancements

- Implement Random Forest Regression.
- Use advanced machine learning algorithms.
- Develop an interactive dashboard.
- Deploy the model as a web application.

---

## Author

Yaswanth Kumar Bandi

CodeAlpha Data Science Internship

Task 4: Sales Prediction using Python