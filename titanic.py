import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


data = pd.read_csv('c:\\Users\\eyade\\Downloads\\train.csv')
print("\n[0] Data Info:")
print(data.info())

print("\n[0.1] Statistical Summary:")
print(data.describe(include="all"))

print(data.dtypes)

print(data.duplicated().sum())
print(data.drop_duplicates())
print(data[data.duplicated()])

print("the mean of age is:",data['Age'].mean())
print("the mean of fare is:",data["Fare"].mean())

print("the median of age is:",data['Age'].median())
print("the median of fare is:",data["Fare"].median())

print("the mode of age is:",data['Age'].mode()[0])
print("the mode of fare is:",data["Fare"].mode()[0])

print("the variance of age is:",data['Age'].var())
print("the variance of fare is:",data["Fare"].var())

print("the standard deviation of age is:",data['Age'].std())
print("the standard deviation of fare is:",data["Fare"].std())

print("the minimum of age is:",data['Age'].min())
print("the minimum of fare is:",data["Fare"].min())

print("the maximum of age is:",data['Age'].max())
print("the maximum of fare is:",data["Fare"].max())

age_skewness = data['Age'].skew()

print("the skewness of age is:",age_skewness)
print("the null values in data are:",data.isnull())
print("the sum of null values in data are:",data.isnull().sum())
print("the not null values in data are:",data.notnull())

data=data.drop(columns='Cabin')

data['Age'] = data['Age'].fillna(data['Age'].mean())

data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

print("the sum of null values after cleaning data are:",data.isnull().sum())


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data['Embarked_encoded'] = le.fit_transform(data['Embarked'])
print(data)

data_encoded = pd.get_dummies(data, columns=["Sex", "Embarked", "Pclass"], drop_first=True)
print("\n[9] data after Encoding:")
print(data_encoded.head())
#
print("\n[11] Survival Rate by Sex:")
print(data.groupby("Sex")["Survived"].mean())

print("\n[12] Survival Rate by Pclass:")
print(data.groupby("Pclass")["Survived"].mean())

print("\n[13] Survival Rate by Embarked:")
print(data.groupby("Embarked")["Survived"].mean())
#
corr_target = data.corr(numeric_only=True)["Survived"].sort_values(ascending=False)
print("\n[10] Correlation with Survived:")
print(corr_target)

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
sns.boxplot(x=data["Age"], color="skyblue")
plt.title("Age Outliers")

plt.subplot(1,2,2)
sns.boxplot(x=data["Fare"], color="lightgreen")
plt.title("Fare Outliers")

plt.tight_layout()
plt.show()

def detect_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    return outliers

outliers_age = detect_outliers_iqr(data, "Age")
outliers_fare = detect_outliers_iqr(data, "Fare")

print("outlairs count in Age:", len(outliers_age))
print("outlairs count in Fare:", len(outliers_fare))
#
data["Fare_log"] = np.log1p(data["Fare"])
sns.histplot(data["Fare_log"], bins=30, kde=True, color="purple")
plt.title("Fare Distribution (Log Transformed)")
plt.show()


plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
sns.histplot(data["Age"], bins=30, kde=True, color="blue")
plt.title("Age Distribution")

plt.subplot(2, 2, 2)
sns.histplot(data["Fare"], bins=30, kde=True, color="green")
plt.title("Fare Distribution")

plt.subplot(2, 2, 3)
sns.countplot(x="Survived", hue="Sex", data=data)
plt.title("Survival by Gender")

plt.subplot(2, 2, 4)
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()
#
plt.figure(figsize=(10, 6))
sns.pairplot(data[["Survived","Age","Fare","Pclass"]], hue="Survived")
plt.show()

