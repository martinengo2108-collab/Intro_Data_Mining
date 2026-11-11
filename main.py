import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

breast_cancer = load_breast_cancer()

print("BREAST CANCER DATASET")
print(breast_cancer)

print("FEATURE NAMES :")
print(breast_cancer.feature_names)


print("TARGET NAMES :")
print(breast_cancer.target_names)

print("SHAPES :")
print(breast_cancer.data.shape)

df_breast=pd.DataFrame(
            breast_cancer.data,
                    columns=breast_cancer.feature_names
                    )
df_breast["target"]=breast_cancer.target

print(df_breast.head())
print("BREAST CANCER INFORMATIONS :")
print(df_breast.info())

print(df_breast.tail())

print("SHAPE :", df_breast.shape)
print("STATISTICS :")

print(df_breast.describe())
print("MISSING VALUES :")
print(df_breast.isnull().sum())

print("\n BREAST CANCER DESCRIPTIVE ANALYSIS")

print("\n Average Values :")
print(df_breast.mean(numeric_only=True))

print("\n Median Values :")
print(df_breast.median(numeric_only=True))

print("\n Mode :")
print(df_breast.mode().iloc[0])

print("\nVariance :")
print(df_breast.var(numeric_only=True))

print("\nStandard deviation :")
print(df_breast.std(numeric_only=True))

print("\nMinimum :")
print(df_breast.min(numeric_only=True))


print("\n Maximum :")
print(df_breast.max(numeric_only=True))

df_breast["diagnosis"]=breast_cancer.target_names[
    breast_cancer.target
]

print("\nNUMBER OF TUMORS PER CATEGORY :")
print(df_breast["diagnosis"].value_counts())

print("\nAVERAGE PER CATEGORY :")
print(df_breast.groupby("diagnosis").mean(numeric_only=True))

plt.figure(figsize=(10, 6))

sns.histplot(data=df_breast, x="mean radius", bins=30, kde=True)

plt.title("Distribution of Average Tumors")
plt.xlabel("Average Tumors")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(9, 6))

sns.boxplot(data=df_breast, x="diagnosis", y="mean radius")

plt.title("Comparing average tumors by diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Average Tumors  ")
plt.show()

