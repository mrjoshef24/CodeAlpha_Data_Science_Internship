import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target
df["species"] = df["species"].map({
    0:"Setosa",
    1:"Versicolor",
    2:"Virginica"
})

print(df.head())

# Dataset Info
print("\nDataset Information")
print(df.info())

# Statistics
print("\nStatistics")
print(df.describe())

# Pairplot
sns.pairplot(df, hue="species")
plt.show()

# Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.drop("species",axis=1).corr(),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.show()