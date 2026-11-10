import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

iris=load_iris()

print("IRIS FLOWER DATASET")

print("Features :")
print(iris.feature_names)

print("Target Names :")
print(iris.target_names)

print("Shapes :")
print(iris.data.shape)

df_iris=pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df_iris["target"]=iris.target
print(df_iris.head())

print(df_iris.head())
print("IRIS FLOWER INFORMATIONS")
print(df_iris.info())

print("SHAPE :", df_iris.shape)
print("STATISTICS :")

print(df_iris.describe())
print("MISSING VALUES :")
print(df_iris.isnull().sum())

print("\n IRIS FLOWER DESCRIPTIVE ANALYSIS")

print("\n Average Values :")
print(df_iris.mean(numeric_only=True))

print("\n Median Values :")
print(df_iris.median(numeric_only=True))

print("\n Mode :")
print(df_iris.mode().iloc[0])

print("\nVariance :")
print(df_iris.var(numeric_only=True))

print("\nStandard deviation :")
print(df_iris.std(numeric_only=True))

print("\nMinimum :")
print(df_iris.min(numeric_only=True))


print("\n Maximum :")
print(df_iris.max(numeric_only=True))

df_iris["species"]=iris.target_names[iris.target]

print("\nNumber of flower's species :")
print(df_iris["species"].value_counts())

print("\n Average per species :")
print(
    df_iris.groupby("species").mean(numeric_only=True)
)

plt.figure(figsize=(10, 6))

sns.histplot(data=df_iris, x="petal length (cm)", bins=15, kde=True)

plt.title("Distribution of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(9, 6))

sns.boxplot(data=df_iris, x="species", y="petal length (cm)")

plt.title(" Petal Length distribution by Species")
plt.xlabel("Petal's Length (cm)" )
plt.ylabel("Frequency")
plt.show()

