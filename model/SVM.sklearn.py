import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.svm import SVC

# 1. Load data
train = pd.read_csv("train.csv")
test  = pd.read_csv("testdata_nolabels.csv")

X        = train.drop(columns=["ID","class"])
y        = train["class"]
X_test   = test.drop(columns=["ID"])
test_ids = test["ID"]

# 2. Preprocessing pipeline
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler",   StandardScaler())
])

# 3. Custom multiclass AUC scorer
def multiclass_auc(y_true, y_proba):
    return roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")

auc_scorer = make_scorer(multiclass_auc, needs_proba=True)

# 4. Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 5. Build pipeline with SVM
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("clf",        SVC(probability=True, random_state=42))
])

# 6. Hyperparameter grid for SVM
param_grid = {
    "clf__C":      [0.1, 1.0, 10.0],
    "clf__kernel": ["rbf", "linear"],
    "clf__gamma":  ["scale", "auto"]
}

# 7. GridSearchCV
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=auc_scorer,
    cv=5,
    n_jobs=-1,
    verbose=0
)
grid.fit(X_train, y_train)

# 8. Evaluate on validation set
y_val_proba = grid.predict_proba(X_val)
val_auc = roc_auc_score(y_val, y_val_proba, multi_class="ovr", average="macro")
print("Best SVM parameters:", grid.best_params_)
print(f"Validation AUC: {val_auc:.4f}")

# 9. Retrain on full training data
best_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("clf",        SVC(
        C=grid.best_params_["clf__C"],
        kernel=grid.best_params_["clf__kernel"],
        gamma=grid.best_params_["clf__gamma"],
        probability=True,
        random_state=42
    ))
])
best_pipeline.fit(X, y)

# 10. Predict on test set and save submission
test_proba = best_pipeline.predict_proba(X_test)
submission = pd.DataFrame({
    "ID":      test_ids,
    "Class0":  test_proba[:, 0],
    "Class1":  test_proba[:, 1],
    "Class2":  test_proba[:, 2]
})
submission.to_csv("submission_svm.csv", index=False)
print("Submission saved to submission_svm.csv")