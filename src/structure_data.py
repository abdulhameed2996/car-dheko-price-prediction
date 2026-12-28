import ast
import pandas as pd


# Reads the "top" part of a cell and returns its facts
def get_facts(text):
    data = ast.literal_eval(text)
    facts = {}
    for item in data["top"]:
        facts[item["key"]] = item["value"]
    return facts


# Reads the bigger "data" part of the specs cell
def get_specs(text):
    data = ast.literal_eval(text)
    specs = {}
    for group in data["data"]:
        for item in group["list"]:
            specs[item["key"]] = item["value"]
    return specs


# Counts how many features a car has
def count_features(text):
    data = ast.literal_eval(text)
    total = 0
    for group in data["data"]:
        total = total + len(group["list"])
    return total


# Turns one city's messy Excel file into one clean table
def process_city(city):
    df = pd.read_excel(f"data/raw/{city}_cars.xlsx")

    # Open the packed columns
    detail = pd.DataFrame(df["new_car_detail"].apply(ast.literal_eval).tolist())
    overview_table = pd.DataFrame(df["new_car_overview"].apply(get_facts).tolist())
    specs_table = pd.DataFrame(df["new_car_specs"].apply(get_facts).tolist())
    more_specs = pd.DataFrame(df["new_car_specs"].apply(get_specs).tolist())

    # Pick only the columns we need
    part1 = detail[["oem", "model", "variantName", "modelYear", "km", "ft",
                    "bt", "transmission", "ownerNo", "price"]]
    part2 = overview_table[["Insurance Validity"]]
    part3 = specs_table[["Mileage", "Engine", "Max Power", "Torque", "Seats"]]
    part4 = more_specs[["Color"]]

    # Join them side by side
    city_table = pd.concat([part1, part2, part3, part4], axis=1)
    city_table["feature_count"] = df["new_car_feature"].apply(count_features)
    city_table["City"] = city.title()
    return city_table


cities = ["bangalore", "chennai", "delhi", "hyderabad", "jaipur", "kolkata"]

# Process each city and collect the tables
tables = []
for city in cities:
    table = process_city(city)
    print(city, table.shape)
    tables.append(table)

# Stack all six tables top to bottom
all_cars = pd.concat(tables, axis=0, ignore_index=True)
print(all_cars.shape)


# Save the big table as a CSV file
all_cars.to_csv("data/cleaned/all_cars_structured.csv", index=False, encoding="utf-8-sig")
print("Saved!")

new_doc = pd.read_csv("data/cleaned/all_cars_structured.csv")
print(new_doc)