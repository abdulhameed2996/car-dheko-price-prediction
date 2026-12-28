import joblib
import matplotlib.pyplot as plt
import pandas as pd

from prepare import text_columns

final_model = joblib.load("models/car_price_model.pkl")

importance = pd.DataFrame({
    "column": final_model.named_steps["prepare"].get_feature_names_out(),
    "score": final_model.named_steps["model"].feature_importances_,
})


# Turns "text__brand_Maruti" into "brand", and "numbers__seats" into "seats"
def original_name(name):
    group, column = name.split("__", 1)
    if group == "text":
        for text_column in text_columns:
            if column.startswith(text_column + "_"):
                return text_column
    return column


importance["column"] = importance["column"].apply(original_name)
totals = importance.groupby("column")["score"].sum().sort_values()

print((totals.sort_values(ascending=False) * 100).round(1))

plt.figure(figsize=(9, 6))
totals.plot(kind="barh", color="steelblue")
plt.title("Power is what the model relies on most")
plt.xlabel("Importance (all bars add up to 1)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("report/07_feature_importance.png")
plt.close()
print("Chart 7 saved!")