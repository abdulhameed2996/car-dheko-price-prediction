import pandas as pd


# Turns text like "₹ 4 Lakh" into a number like 400000
def clean_price(text):
    text = text.replace("₹", "").replace(",", "").strip()
    if "Crore" in text:
        number = float(text.replace("Crore", "")) * 10000000
    elif "Lakh" in text:
        number = float(text.replace("Lakh", "")) * 100000
    else:
        number = float(text)
    return round(number)


cars = pd.read_csv("data/cleaned/all_cars_structured.csv")

cars["price_rs"] = cars["price"].apply(clean_price)

print(cars[["price", "price_rs"]].head())
print(cars["price_rs"].min(), cars["price_rs"].max())

# Turns text like "1,20,000" into the number 120000
def clean_km(text):
    text = str(text).replace(",", "")
    return int(text)


cars["km_driven"] = cars["km"].apply(clean_km)

print(cars[["km", "km_driven"]].head())
print(cars["km_driven"].min(), cars["km_driven"].max())

# Takes the first number out of text like "23.1 kmpl"
def first_number(column):
    return column.str.extract(r"(\d+\.?\d*)")[0].astype(float)


cars["mileage"] = first_number(cars["Mileage"])
cars["engine_cc"] = first_number(cars["Engine"])
cars["power_bhp"] = first_number(cars["Max Power"])

print(cars[["Mileage", "mileage", "Engine", "engine_cc", "Max Power", "power_bhp"]].head())
print(cars[["mileage", "engine_cc", "power_bhp"]].agg(["min", "max"]))

# Torque: most rows use Nm, but some use kgm (1 kgm = 9.81 Nm)
torque = first_number(cars["Torque"])
has_nm = cars["Torque"].str.lower().str.contains("nm", na=False)
is_kgm = ~has_nm & (torque < 60)

cars["torque_nm"] = torque
cars.loc[is_kgm, "torque_nm"] = torque * 9.81

print(is_kgm.sum())
print(cars.loc[is_kgm, ["model", "Torque", "torque_nm"]].head())
print(cars["torque_nm"].min(), cars["torque_nm"].max())

# Insurance: join repeated names and mark unclear values as "Not Available"
cars["insurance"] = cars["Insurance Validity"].replace({
    "Third Party insurance": "Third Party",
    "1": "Not Available",
    "2": "Not Available",
})
cars["insurance"] = cars["insurance"].fillna("Not Available")

print(cars["Insurance Validity"].value_counts(dropna=False))
print(cars["insurance"].value_counts(dropna=False))

# Remove repeated rows
print("Before:", cars.shape)
cars = cars.drop_duplicates()
print("After:", cars.shape)

# Give the columns clear names and keep only the ones we need
cars = cars.rename(columns={
    "oem": "brand",
    "modelYear": "model_year",
    "ft": "fuel_type",
    "bt": "body_type",
    "ownerNo": "owners",
    "Seats": "seats",
    "City": "city",
})
cars = cars[["brand", "model", "model_year", "km_driven", "fuel_type",
             "body_type", "transmission", "owners", "insurance", "mileage",
             "engine_cc", "power_bhp", "torque_nm", "seats",
             "feature_count", "city", "price_rs"]]

print(cars.shape)
print(cars.isna().sum())

# Electric cars have no fuel mileage or engine size, so 0 means "not applicable"
electric = cars["fuel_type"] == "Electric"
cars.loc[electric, ["mileage", "engine_cc"]] = 0

# A feature count of 0 is really a missing value
cars["feature_count"] = cars["feature_count"].replace(0, float("nan"))

# Fill number columns: first with the same model's median, then the overall median
number_columns = ["mileage", "engine_cc", "power_bhp", "torque_nm",
                  "seats", "feature_count"]
for column in number_columns:
    model_median = cars.groupby("model")[column].transform("median")
    cars[column] = cars[column].fillna(model_median)
    cars[column] = cars[column].fillna(cars[column].median())

# Fill the 4 missing body types using what we know about these models
cars["body_type"] = cars["body_type"].fillna(cars["model"].map({
    "Maruti Eeco": "Minivans",
    "Toyota Vellfire": "MUV",
}))

print(cars.isna().sum().sum())
print(cars[number_columns].agg(["min", "max"]))

# IQR method: find the normal range for km
q1 = cars["km_driven"].quantile(0.25)
q3 = cars["km_driven"].quantile(0.75)
iqr = q3 - q1
upper_limit = q3 + 1.5 * iqr
print("IQR upper limit:", upper_limit)
print("Cars above it:", (cars["km_driven"] > upper_limit).sum())

# Remove only the impossible values
possible = (cars["km_driven"] > 0) & (cars["km_driven"] <= 300000)
print(cars.loc[~possible, ["model", "model_year", "km_driven"]])
cars = cars[possible]
print(cars.shape)

# Save the clean table
cars.to_csv("data/cleaned/cars_clean.csv", index=False)
print("Saved!")