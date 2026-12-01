"""Train and compare regression models that predict student exam scores."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "student_habits_performance.csv"
TARGET = "exam_score"

# 1. Load + clean
df = pd.read_csv(DATA_PATH).drop(columns=["student_id"])  # ID is not a feature
X, y = df.drop(columns=[TARGET]), df[TARGET]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

# 2. Preprocessing (missing values: parental_education_level has ~9% NaN)
preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Compare models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results.append({
        "Model": name,
        "R2": r2_score(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    })
    fitted[name] = pipe

results = pd.DataFrame(results).sort_values("R2", ascending=False)
print(results.round(3).to_string(index=False))

# 4. Tune the best-performing model family (Ridge is fast and strong here)
best_name = results.iloc[0]["Model"]
print(f"\nBest model: {best_name}")

if best_name in ("Linear Regression", "Ridge"):
    search = GridSearchCV(
        Pipeline([("prep", preprocess), ("model", Ridge())]),
        {"model__alpha": [0.01, 0.1, 1, 10, 100]}, cv=5, scoring="r2",
    )
    search.fit(X_train, y_train)
    final = search.best_estimator_
    print("Tuned params:", search.best_params_)
else:
    final = fitted[best_name]

pred = final.predict(X_test)
print(f"Final test R2:  {r2_score(y_test, pred):.3f}")
print(f"Final test MAE: {mean_absolute_error(y_test, pred):.2f} points")

# 5. Save for the Streamlit app
joblib.dump(final, "exam_model.joblib")
print("Saved exam_model.joblib")
