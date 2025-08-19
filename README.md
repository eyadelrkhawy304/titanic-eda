# 🛳 Titanic Dataset - Exploratory Data Analysis (EDA)

## 📌 Overview
This project explores the famous Titanic dataset using Python.  
The main goal is to clean the data, analyze key patterns, detect outliers, and visualize relationships that may explain survival chances.

## 🔧 Steps Covered
1. **Data Understanding**
   - Loaded dataset
   - Checked data types, null values, duplicates
   - Basic descriptive statistics (`mean`, `median`, `mode`, `variance`, `std`, etc.)

2. **Data Cleaning**
   - Dropped irrelevant columns (`Cabin`)
   - Handled missing values (`Age` filled with mean, `Embarked` filled with mode)

3. **Encoding**
   - Label Encoding for `Embarked`
   - One-Hot Encoding for `Sex`, `Pclass`, `Embarked`

4. **Outlier Detection & Treatment**
   - Detected outliers in `Age` and `Fare` using IQR
   - Visualized with Boxplots
   - Applied log transformation to `Fare`

5. **Data Analysis**
   - Correlation analysis with target (`Survived`)
   - Survival rate analysis by `Sex`, `Pclass`, and `Embarked`

6. **Visualization**
   - Histograms (Age, Fare)
   - Countplot (Survival by Gender)
   - Correlation Heatmap
   - Pairplot (Survived vs Age, Fare, Pclass)

## 📊 Key Insights
- Females had a much higher survival rate compared to males.
- Passengers in 1st class had better survival chances than those in 2nd or 3rd class.
- Higher ticket fares were correlated with higher survival probability.
- Outliers exist in `Fare` (very expensive tickets) and some extreme ages.

## 🛠 Tools & Libraries
- Python
- Pandas, Numpy
- Matplotlib, Seaborn, Plotly
- Scikit-learn (for encoding)

## 🚀 How to Run
1. Clone this repository
2. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn plotly scikit-learn
