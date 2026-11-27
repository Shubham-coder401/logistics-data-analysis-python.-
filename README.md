# logistics-data-analysis-python.-

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("delivery_prediction_dataset.csv")
X = df.drop(columns=["Shipment_ID", "Delivery_Time_days"])
y = df["Delivery_Time_days"]
numeric = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(exclude="number").columns

preprocess = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", RandomForestRegressor(random_state=27))
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=27
)
params = {"model__n_estimators":[100,180],
          "model__max_depth":[8,14,None],
          "model__min_samples_leaf":[1,2,4]}
search = GridSearchCV(pipeline, params, cv=5,
                      scoring="neg_mean_absolute_error", n_jobs=-1)
search.fit(X_train, y_train)
pred = search.predict(X_test)
print("Best parameters:", search.best_params_)
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", mean_squared_error(y_test, pred)**0.5)
print("R2:", r2_score(y_test, pred))
