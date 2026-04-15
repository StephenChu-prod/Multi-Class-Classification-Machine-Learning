# import pandas as pd
# import numpy as np

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.metrics import roc_auc_score
# from sklearn.ensemble import RandomForestClassifier

# # 1. Load data
# train = pd.read_csv("train.csv")
# test  = pd.read_csv("testdata_nolabels.csv")

# X        = train.drop(columns=["ID","class"])
# y        = train["class"]
# X_test   = test.drop(columns=["ID"])
# test_ids = test["ID"]

# # 2. Preprocessing pipeline
# preprocessor = Pipeline([
#     ("imputer", SimpleImputer(strategy="mean")),
#     ("scaler",   StandardScaler())
# ])

# # 3. Split into train and validation
# X_train, X_val, y_train, y_val = train_test_split(
#     X, y, test_size=0.2, stratify=y, random_state=42
# )

# # 4. Build pipeline with RandomForest
# pipeline = Pipeline([
#     ("preprocess", preprocessor),
#     ("clf",        RandomForestClassifier(random_state=42, n_jobs=-1))
# ])

# # 5. Hyperparameter grid
# param_grid = {
#     "clf__n_estimators":     [100, 200, 500],
#     "clf__max_depth":        [None, 10, 20],
#     "clf__min_samples_split":[2, 5],
#     "clf__min_samples_leaf": [1, 2]
# }

# # 6. Grid search using built-in 'roc_auc_ovr' scorer
# grid = GridSearchCV(
#     estimator=pipeline,
#     param_grid=param_grid,
#     scoring="roc_auc_ovr",
#     cv=5,
#     n_jobs=-1,
#     verbose=0
# )
# grid.fit(X_train, y_train)

# # 7. Validate on held-out set
# y_val_proba = grid.predict_proba(X_val)
# val_auc = roc_auc_score(y_val, y_val_proba, multi_class="ovr", average="macro")
# print("Best RF params:", grid.best_params_)
# print(f"Validation AUC: {val_auc:.4f}")

# # 8. Retrain best model on full training data
# best_pipeline = Pipeline([
#     ("preprocess", preprocessor),
#     ("clf",        RandomForestClassifier(
#         **{k.replace("clf__", ""): v for k,v in grid.best_params_.items()},
#         random_state=42,
#         n_jobs=-1
#     ))
# ])
# best_pipeline.fit(X, y)

# # 9. Predict on test set and save submission
# test_proba = best_pipeline.predict_proba(X_test)
# submission = pd.DataFrame({
#     "ID":      test_ids,
#     "Class0":  test_proba[:, 0],
#     "Class1":  test_proba[:, 1],
#     "Class2":  test_proba[:, 2]
# })
# submission.to_csv("submission_random_forest.csv", index=False)
# print("Submission saved to submission_random_forest.csv")

import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, ParameterGrid, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

# 1. Load data
train   = pd.read_csv("train.csv")
test    = pd.read_csv("testdata_nolabels.csv")
X       = train.drop(columns=["ID","class"])
y       = train["class"]
X_test  = test.drop(columns=["ID"])
ids_test= test["ID"]

# 2. Build preprocessing + model pipeline
pipe = Pipeline([
    ("imputer",  SimpleImputer(strategy="mean")),
    ("scaler",   StandardScaler()),
    ("clf",      RandomForestClassifier(random_state=42, n_jobs=-1))
])

# 3. Train/val split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Define parameter grid
param_grid = {
    "clf__n_estimators":     [100, 200, 500],
    "clf__max_depth":        [None, 10, 20],
    "clf__min_samples_split":[2, 5],
    "clf__min_samples_leaf": [1, 2]
}
grid = list(ParameterGrid(param_grid))

# 5. Manual grid search with tqdm progress bar
best_score = -np.inf
best_params = None

print("🔍 Running manual grid search...")
for params in tqdm(grid, desc="Grid Progress"):
    pipe.set_params(**params)
    # 5‐fold CV on training split
    scores = cross_val_score(
        pipe, X_train, y_train,
        cv=5,
        scoring="roc_auc_ovr",
        n_jobs=-1
    )
    mean_score = scores.mean()
    if mean_score > best_score:
        best_score = mean_score
        best_params = params

print(f"\n🏅 Best CV AUC: {best_score:.4f}")
print(f"🏅 Best params: {best_params}")

# 6. Retrain best model on full training data
pipe.set_params(**best_params)
pipe.fit(X, y)

# 7. Validate on hold‐out set
val_proba = pipe.predict_proba(X_val)
val_auc   = roc_auc_score(y_val, val_proba, multi_class="ovr", average="macro")
print(f"Hold‐out Validation AUC: {val_auc:.4f}")

# 8. Predict on test and save submission
test_proba = pipe.predict_proba(X_test)
submission = pd.DataFrame({
    "ID":      ids_test,
    "Class0":  test_proba[:,0],
    "Class1":  test_proba[:,1],
    "Class2":  test_proba[:,2]
})
submission.to_csv("submission_random_forest_tqdm.csv", index=False)
print("✅ Saved submission_random_forest_tqdm.csv")


# import pandas as pd
# import numpy as np
# from tqdm import tqdm
# from itertools import product

# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler
# from sklearn.decomposition import PCA
# from sklearn.pipeline import Pipeline
# from sklearn.model_selection import train_test_split, ParameterGrid, cross_val_score
# from sklearn.metrics import roc_auc_score
# from sklearn.ensemble import RandomForestClassifier

# # 1. Load data
# train   = pd.read_csv("train.csv")
# test    = pd.read_csv("testdata_nolabels.csv")
# X       = train.drop(columns=["ID","class"])
# y       = train["class"]
# X_test  = test.drop(columns=["ID"])
# ids_test= test["ID"]

# # 2. Split hold‐out set
# X_train, X_val, y_train, y_val = train_test_split(
#     X, y, test_size=0.2, stratify=y, random_state=42
# )

# # 3. Build pipeline:
# #    - impute → scale → PCA(d=0.95) → RF(class_weight='balanced', oob_score=True)
# pipe = Pipeline([
#     ("imputer", SimpleImputer(strategy="mean")),
#     ("scaler",   StandardScaler()),
#     ("pca",      PCA(n_components=0.95, random_state=42)),
#     ("clf",      RandomForestClassifier(
#                      random_state=42,
#                      class_weight="balanced",
#                      oob_score=True,
#                      n_jobs=-1
#                ))
# ])

# # 4. Define hyperparameter grid
# param_grid = {
#     "clf__n_estimators":     [100, 200, 500],
#     "clf__max_depth":        [None, 10, 20],
#     "clf__min_samples_split":[2, 5],
#     "clf__min_samples_leaf": [1, 2],
#     "clf__max_features":     ["sqrt", "log2", 0.5]  # half features
# }
# grid = list(ParameterGrid(param_grid))

# # 5. Manual grid search with tqdm
# best_score  = -np.inf
# best_params = None

# print("🔍 Starting manual grid search...")
# for params in tqdm(grid, desc="Grid Progress"):
#     pipe.set_params(**params)
#     # 5-fold CV on train split, scoring by multiclass-ovr AUC
#     scores = cross_val_score(
#         pipe,
#         X_train, y_train,
#         cv=5,
#         scoring="roc_auc_ovr",
#         n_jobs=-1
#     )
#     mean_auc = scores.mean()
#     if mean_auc > best_score:
#         best_score  = mean_auc
#         best_params = params

# print(f"\n🏆 Best CV AUC: {best_score:.4f}")
# print("🏆 Best params:", best_params)

# # 6. Retrain on full training data (train+val)
# pipe.set_params(**best_params)
# pipe.fit(X, y)

# # Optional: inspect OOB score
# if hasattr(pipe.named_steps["clf"], "oob_score_"):
#     print("OOB score:", pipe.named_steps["clf"].oob_score_)

# # 7. Evaluate on hold-out set
# val_proba = pipe.predict_proba(X_val)
# val_auc   = roc_auc_score(y_val, val_proba, multi_class="ovr", average="macro")
# print(f"Hold-out AUC: {val_auc:.4f}")

# # 8. Predict on test set & save submission
# test_proba = pipe.predict_proba(X_test)
# submission = pd.DataFrame({
#     "ID":      ids_test,
#     "Class0":  test_proba[:,0],
#     "Class1":  test_proba[:,1],
#     "Class2":  test_proba[:,2]
# })
# submission.to_csv("submission_rf_improved.csv", index=False)
# print("✅ Saved submission_rf_improved.csv")