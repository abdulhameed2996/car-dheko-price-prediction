import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

cars = pd.read_csv("data/cleaned/cars_clean.csv")

# X = the details we know, y = the price we want to predict
X = cars.drop(columns=["price_rs"])
y = cars["price_rs"]

# Keep 20% of the cars aside for the final test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

text_columns = ["brand", "model", "fuel_type", "body_type",
                "transmission", "insurance", "city"]
number_columns = ["model_year", "km_driven", "owners", "mileage", "engine_cc",
                  "power_bhp", "torque_nm", "seats", "feature_count"]

# Text becomes 0/1 columns, numbers are scaled between 0 and 1
preprocessor = ColumnTransformer([
    ("text", OneHotEncoder(handle_unknown="ignore"), text_columns),
    ("numbers", MinMaxScaler(), number_columns),
])

X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)

# Train four models and score each one on the same test cars
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

results = []
for name, model in models.items():
    model.fit(X_train_ready, y_train)
    predictions = model.predict(X_test_ready)
    results.append({
        "model": name,
        "train_R2": r2_score(y_train, model.predict(X_train_ready)),
        "test_R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
    })
    print(name, "done")

results = pd.DataFrame(results)
print(results.round(3).to_string())

# Cross-validation: test each model 5 times on different parts of the training data
print("Cross-validation:")
for name, model in models.items():
    pipeline = Pipeline([("prepare", preprocessor), ("model", model)])
    scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")
    print(name, scores.round(3), "average:", scores.mean().round(3))