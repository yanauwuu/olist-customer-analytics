# ML baseline: repeat purchase prediction

from pathlib import Path
import numpy as np
import pandas as pd

outputs_dir = Path("../outputs")
outputs_dir.mkdir(exist_ok=True)

# This code expects that `delivered` and `order_value` already exist
# from the previous customer analytics part of the notebook.

order_item_features = (
    delivered
    .groupby("order_id", as_index=False)
    .agg(
        items_count=("product_id", "count"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        unique_categories=("product_category_name_english", "nunique"),
        avg_item_price=("price", "mean"),
        max_item_price=("price", "max"),
    )
)

main_category = (
    delivered
    .groupby(["order_id", "product_category_name_english"])
    .size()
    .reset_index(name="cnt")
    .sort_values(["order_id", "cnt"], ascending=[True, False])
    .drop_duplicates("order_id")
    [["order_id", "product_category_name_english"]]
    .rename(columns={"product_category_name_english": "main_category"})
)

orders_for_ml = (
    order_value
    .merge(order_item_features, on="order_id", how="left")
    .merge(main_category, on="order_id", how="left")
    .sort_values(["customer_unique_id", "order_purchase_timestamp"])
    .copy()
)

orders_for_ml["order_number"] = orders_for_ml.groupby("customer_unique_id").cumcount() + 1
orders_for_ml["customer_orders_total"] = orders_for_ml.groupby("customer_unique_id")["order_id"].transform("nunique")

first_orders = orders_for_ml[orders_for_ml["order_number"] == 1].copy()
first_orders["repeat_purchase"] = (first_orders["customer_orders_total"] > 1).astype(int)
first_orders["purchase_month"] = first_orders["order_purchase_timestamp"].dt.month
first_orders["purchase_dayofweek"] = first_orders["order_purchase_timestamp"].dt.dayofweek
first_orders["freight_share"] = first_orders["freight_value_corrected"] / first_orders["total_order_value"]
first_orders["freight_share"] = first_orders["freight_share"].replace([np.inf, -np.inf], np.nan).fillna(0)

target_distribution = (
    first_orders["repeat_purchase"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
    .reset_index()
)
target_distribution.columns = ["repeat_purchase", "share_percent"]
target_distribution.to_csv(outputs_dir / "target_distribution.csv", index=False)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

numeric_features = [
    "total_order_value",
    "product_value",
    "freight_value_corrected",
    "freight_share",
    "items_count",
    "unique_products",
    "unique_sellers",
    "unique_categories",
    "avg_item_price",
    "max_item_price",
    "purchase_month",
    "purchase_dayofweek",
]

categorical_features = ["customer_state", "main_category"]

X = first_orders[numeric_features + categorical_features].copy()
y = first_orders["repeat_purchase"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

dummy_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DummyClassifier(strategy="most_frequent")),
])

logreg_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])

dummy_model.fit(X_train, y_train)
logreg_model.fit(X_train, y_train)

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

results = pd.DataFrame([
    evaluate_model(dummy_model, X_test, y_test, "Dummy baseline"),
    evaluate_model(logreg_model, X_test, y_test, "Logistic Regression"),
])
results.to_csv(outputs_dir / "model_metrics.csv", index=False)
print(results)

import matplotlib.pyplot as plt

y_pred = logreg_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm)
ax.set_title("Confusion matrix: repeat purchase prediction")
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["No repeat", "Repeat"])
ax.set_yticklabels(["No repeat", "Repeat"])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.savefig(outputs_dir / "confusion_matrix.png", dpi=200)
plt.show()

print(classification_report(y_test, y_pred, target_names=["No repeat", "Repeat"], zero_division=0))

feature_names = logreg_model.named_steps["preprocessor"].get_feature_names_out()
coefs = logreg_model.named_steps["model"].coef_[0]
importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefs,
    "abs_coefficient": np.abs(coefs),
}).sort_values("abs_coefficient", ascending=False)
importance.to_csv(outputs_dir / "feature_importance_logreg.csv", index=False)
print(importance.head(15))

top_features = importance.head(15).sort_values("abs_coefficient")
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top_features["feature"], top_features["coefficient"])
ax.set_title("Top logistic regression coefficients")
ax.set_xlabel("Coefficient value")
plt.tight_layout()
plt.savefig(outputs_dir / "top_logreg_coefficients.png", dpi=200)
plt.show()
