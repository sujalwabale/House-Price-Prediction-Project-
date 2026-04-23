# House-Price-Prediction-Project-
from sklearn.datasets import fetch_california_housing
import pandas as pd
import matplotlib.pyplot as plt

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['price'] = housing.target   # median house value in $100,000s

print(df.shape)        # (20640, 9)
print(df.describe())   # stats: mean, std, min, max per column
print(df.isnull().sum()) # check for missing values

# Visualise the target distribution
df['price'].hist(bins=50, figsize=(8,4))
plt.xlabel('Median house value ($100k)')
plt.title('Price distribution')
plt.show()
