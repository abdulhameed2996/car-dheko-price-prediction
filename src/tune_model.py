from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from prepare import X_train, preprocessor, y_train

# Settings to try for each model
searches = {
    "Random Forest": (
        RandomForestRegressor(random_state=42),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 15, 25],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.3, 0.5, 1.0],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingRegressor(random_state=42),
        {
            "model__n_estimators": [200, 400, 600],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth": [3, 4, 5],
            "model__subsample": [0.7, 1.0],
        },
    ),
}

for name, (model, settings) in searches.items():
    pipeline = Pipeline([("prepare", preprocessor), ("model", model)])
    search = RandomizedSearchCV(pipeline, settings, n_iter=10, cv=5,
                                scoring="r2", random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    print(name)
    print("  Best R2:", round(search.best_score_, 3))
    print("  Best settings:", search.best_params_)