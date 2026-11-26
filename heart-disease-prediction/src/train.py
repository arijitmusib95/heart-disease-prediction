"""Train and compare models for heart disease prediction.

Run from the project root:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TARGET = "Heart Disease"
NUMERIC = ["Age", "Cholesterol", "Blood Pressure", "Heart Rate",
           "Exercise Hours", "Stress Level", "Blood Sugar"]
CATEGORICAL = ["Gender", "Smoking", "Alcohol Intake", "Family History", "Diabetes",
               "Obesity", "Exercise Induced Angina", "Chest Pain Type"]


def load_data():
    # keep_default_na=False: "None" in Alcohol Intake means "does not drink",
    # NOT a missing value (pandas would otherwise turn it into NaN).
    df = pd.read_csv(ROOT / "data" / "heart_disease_dataset.csv", keep_default_na=False)
    return df.drop_duplicates()


def make_pipeline(classifier, scale=True):
    pre = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("clf", classifier)])


def main():
    df = load_data()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000)),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=42,
                                   class_weight="balanced"), scale=False),
        "KNN": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({"Model": name, "CV F1 (train)": cv_f1,
                     "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred),
                     "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred)})
    results = pd.DataFrame(rows).round(4)
    print(results.to_string(index=False))

    # choose the best model on cross-validated F1 (not on the test set)
    best_name = results.loc[results["CV F1 (train)"].idxmax(), "Model"]
    best = models[best_name]
    print("\nBest model:", best_name)

    fig_dir = ROOT / "reports" / "figures"
    results.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(
        kind="bar", figsize=(9, 5), ylim=(0, 1.05), rot=0, title="Model comparison (test set)")
    plt.tight_layout(); plt.savefig(fig_dir / "model_comparison.png", dpi=150); plt.close()

    ConfusionMatrixDisplay.from_estimator(
        best, X_test, y_test, display_labels=["No Disease", "Disease"], cmap="Blues")
    plt.title(f"{best_name} - Confusion Matrix")
    plt.tight_layout(); plt.savefig(fig_dir / "confusion_matrix.png", dpi=150); plt.close()

    clf = best.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        names = best.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(clf.feature_importances_, index=names).sort_values()
        imp.index = [n.split("__", 1)[1] for n in imp.index]
        imp.plot(kind="barh", figsize=(9, 7), title=f"{best_name} - Feature importance")
        plt.tight_layout(); plt.savefig(fig_dir / "feature_importance.png", dpi=150); plt.close()

    sns.heatmap(df[NUMERIC + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap"); plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=150); plt.close()

    joblib.dump(best, ROOT / "models" / "heart_disease_model.pkl")
    json.dump({"best_model": best_name, "numeric": NUMERIC, "categorical": CATEGORICAL},
              open(ROOT / "models" / "model_info.json", "w"), indent=2)
    print("Saved model + figures.")


if __name__ == "__main__":
    main()
