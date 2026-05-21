import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

import pickle

df = pd.read_csv("heart_disease.csv")

pd.set_option('display.max_columns', None)

print(df.head())

print(df.info())

print(df.isnull().sum())

print(df.duplicated().sum())

num_cols = [
    'Age',
    'Blood Pressure',
    'Cholesterol Level',
    'BMI',
    'Sleep Hours',
    'Triglyceride Level',
    'Fasting Blood Sugar',
    'CRP Level',
    'Homocysteine Level'
]

cat_cols = [
    'Gender',
    'Exercise Habits',
    'Smoking',
    'Family Heart Disease',
    'Diabetes',
    'High Blood Pressure',
    'Low HDL Cholesterol',
    'High LDL Cholesterol',
    'Alcohol Consumption',
    'Stress Level',
    'Sugar Consumption'
]

cat_cols = [
    'Gender',
    'Exercise Habits',
    'Smoking',
    'Family Heart Disease',
    'Diabetes',
    'High Blood Pressure',
    'Low HDL Cholesterol',
    'High LDL Cholesterol',
    'Alcohol Consumption',
    'Stress Level',
    'Sugar Consumption'
]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(df.isnull().sum())

print(df.describe())

print(df['Heart Disease Status'].value_counts())

# Visual analysis

df['Heart Disease Status'].value_counts().plot(kind='bar')

plt.title("Heart Disease Status")
plt.xlabel("Status")
plt.ylabel("Count")

plt.show()

df[num_cols].hist(figsize=(15,10))

plt.tight_layout()

plt.show()

for col in num_cols:

    plt.figure(figsize=(5,3))

    plt.boxplot(df[col])

    plt.title(col)

    plt.show()

for col in cat_cols:

    df[col].value_counts().plot(kind='bar')

    plt.title(col)

    plt.show()

corr = df.corr(numeric_only=True)

plt.figure(figsize=(12,8))

plt.imshow(corr, cmap='coolwarm')

plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)

plt.title("Correlation Matrix")

plt.show()

le = LabelEncoder()

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

df['Heart Disease Status'] = le.fit_transform(
    df['Heart Disease Status']
)

X = df.drop('Heart Disease Status', axis=1)

y = df['Heart Disease Status']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = XGBClassifier()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

pickle.dump(model, open('model.pkl', 'wb'))

