import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

text_columns = ["brand", "model", "fuel_type", "body_type",
                "transmission", "insurance", "city"]
number_columns = ["model_year", "km_driven", "owners", "mileage", "engine_cc",
                  "power_bhp", "torque_nm", "seats", "feature_count"]

cars = pd.read_csv("data/cleaned/cars_clean.csv")
X = cars.drop(columns=["price_rs"])
y = cars["price_rs"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer([
    ("text", OneHotEncoder(handle_unknown="ignore"), text_columns),
    ("numbers", MinMaxScaler(), number_columns),
])