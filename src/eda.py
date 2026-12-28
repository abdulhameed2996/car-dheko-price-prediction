import pandas as pd

cars = pd.read_csv("data/cleaned/cars_clean.csv")

print(cars.shape)
print(cars[["price_rs", "km_driven", "model_year"]].describe().round(0))
print("Most common price:", cars["price_rs"].mode()[0])
print(cars["brand"].value_counts().head(5))

import matplotlib.pyplot as plt
import seaborn as sns

# Chart 1: how prices are spread
cars["price_lakh"] = cars["price_rs"] / 100000

plt.figure(figsize=(9, 5))
sns.histplot(cars["price_lakh"], bins=range(0, 62, 2))
plt.title("Most used cars cost less than 10 lakh")
plt.xlabel("Price (lakh rupees)")
plt.ylabel("Number of cars")
plt.savefig("report/01_price_distribution.png")
plt.close()
print("Chart 1 saved!")

# Chart 2: does a newer car cost more?
recent = cars[cars["model_year"] >= 2008]

plt.figure(figsize=(11, 5))
sns.boxplot(x="model_year", y="price_lakh", data=recent,
            color="skyblue", showfliers=False)
plt.title("Newer cars cost more")
plt.xlabel("Model year")
plt.ylabel("Price (lakh rupees)")
plt.savefig("report/02_price_by_year.png")
plt.close()
print("Chart 2 saved!")

# Chart 3: does driving more lower the price?
plt.figure(figsize=(9, 5))
sns.scatterplot(x="km_driven", y="price_lakh", data=cars, alpha=0.3, s=15)
plt.ylim(0, 100)
plt.title("Expensive cars usually have low km")
plt.xlabel("Km driven")
plt.ylabel("Price (lakh rupees)")
plt.savefig("report/03_price_vs_km.png")
plt.close()
print("Chart 3 saved!")

print(round(cars["km_driven"].corr(cars["price_lakh"]), 2))


# Chart 4: which numbers move together with price?
numbers = cars[["price_lakh", "model_year", "km_driven", "owners", "mileage",
                "engine_cc", "power_bhp", "torque_nm", "seats", "feature_count"]]

plt.figure(figsize=(10, 8))
sns.heatmap(numbers.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1)
plt.title("Power and torque have the strongest link with price")
plt.tight_layout()
plt.savefig("report/04_correlation_heatmap.png")
plt.close()
print("Chart 4 saved!")

print(numbers.corr()["price_lakh"].sort_values(ascending=False).round(2))


# Chart 5: typical price for each group
groups = ["fuel_type", "transmission", "body_type", "city"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for column, ax in zip(groups, axes.flatten()):
    typical = cars.groupby(column)["price_lakh"].median().sort_values()
    typical.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Median price by {column}")
    ax.set_xlabel("Price (lakh rupees)")
    ax.set_ylabel("")
plt.tight_layout()
plt.savefig("report/05_price_by_group.png")
plt.close()
print("Chart 5 saved!")

print(cars.groupby("transmission")["price_lakh"].median())