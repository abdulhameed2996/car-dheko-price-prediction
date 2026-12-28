import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from prepare import X_test, X_train, preprocessor, y_test, y_train

# The best model, with the settings we found in tuning
final_model = Pipeline([
    ("prepare", preprocessor),
    ("model", GradientBoostingRegressor(
        n_estimators=600, learning_rate=0.2, max_depth=5,
        subsample=0.7, random_state=42)),
])
final_model.fit(X_train, y_train)
predictions = final_model.predict(X_test)

print("R2:", round(r2_score(y_test, predictions), 3))
print("MAE:", round(mean_absolute_error(y_test, predictions)))
print("MSE:", round(mean_squared_error(y_test, predictions)))

# How big is the mistake on a typical car?
error = abs(y_test - predictions)
print("Median error:", round(error.median()))
print("Error under 10 lakh cars:", round(error[y_test < 1000000].mean()))
print("Error 10 lakh and above:", round(error[y_test >= 1000000].mean()))
print("Lowest prediction:", round(predictions.min()))

# Chart 6: actual price against predicted price
plt.figure(figsize=(7, 7))
plt.scatter(y_test / 100000, predictions / 100000, alpha=0.4, s=15)
plt.plot([0, 100], [0, 100], color="red")
plt.xlim(0, 100)
plt.ylim(0, 100)
plt.title("Predictions close to the red line are good")
plt.xlabel("Actual price (lakh rupees)")
plt.ylabel("Predicted price (lakh rupees)")
plt.savefig("report/06_actual_vs_predicted.png")
plt.close()

joblib.dump(final_model, "models/car_price_model.pkl")
print("Model saved!")