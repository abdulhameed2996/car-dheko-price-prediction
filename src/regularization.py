from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from prepare import X_train, preprocessor, y_train

models = {
    "Linear (no penalty)": LinearRegression(),
    "Ridge alpha=0.1": Ridge(alpha=0.1),
    "Ridge alpha=1": Ridge(alpha=1),
    "Ridge alpha=10": Ridge(alpha=10),
    "Lasso alpha=10": Lasso(alpha=10, max_iter=50000),
    "Lasso alpha=100": Lasso(alpha=100, max_iter=50000),
    "Lasso alpha=1000": Lasso(alpha=1000, max_iter=50000),
}

for name, model in models.items():
    pipeline = Pipeline([("prepare", preprocessor), ("model", model)])
    score = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2").mean()
    pipeline.fit(X_train, y_train)
    used = (pipeline.named_steps["model"].coef_ != 0).sum()
    print(f"{name:20} R2: {score:.3f}  columns used: {used}")