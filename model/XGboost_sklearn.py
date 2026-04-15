import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# === Load and preprocess data ===
train = pd.read_csv('train.csv')
test = pd.read_csv('testdata_nolabels.csv')

X = train.drop(columns=['ID', 'class']).values
y = train['class'].values
X_test = test.drop(columns=['ID']).values
test_ids = test['ID']

imputer = SimpleImputer().fit(X)
X = imputer.transform(X)
X_test = imputer.transform(X_test)

scaler = StandardScaler().fit(X)
X = scaler.transform(X)
X_test = scaler.transform(X_test)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# === Hyperparameter grid ===
param_grid = {
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5],
    'n_estimators': [100, 200]
}

# === Model candidates ===
models = {
    'xgb': xgb.XGBClassifier(objective='multi:softprob', num_class=3, use_label_encoder=False, verbosity=0),
    'lgb': lgb.LGBMClassifier(objective='multiclass', num_class=3, verbose=-1),
    'cat': cb.CatBoostClassifier(loss_function='MultiClass', verbose=0)
}

# === Grid search manually
best_auc = -1
best_model_name = None
best_model_instance = None
best_test_probs = None

print("🔍 Starting model search...")
for model_name, base_model in models.items():
    for lr in param_grid['learning_rate']:
        for depth in param_grid['max_depth']:
            for n_est in param_grid['n_estimators']:
                model = base_model.__class__(**base_model.get_params())
                model.set_params(learning_rate=lr, max_depth=depth, n_estimators=n_est)
                
                model.fit(X_train, y_train)
                val_probs = model.predict_proba(X_val)
                val_auc = roc_auc_score(y_val, val_probs, average='macro', multi_class='ovr')
                
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_model_name = model_name
                    best_model_instance = model
                    best_test_probs = model.predict_proba(X_test)

print(f"\nBest Model: {best_model_name.upper()} | Val AUC: {best_auc:.4f}")

# === Save Kaggle submission ===
submission = pd.DataFrame({
    'ID': test_ids,
    'class_0': best_test_probs[:, 0],
    'class_1': best_test_probs[:, 1],
    'class_2': best_test_probs[:, 2],
})
submission.to_csv(f'submission_best_gbm_{best_model_name}.csv', index=False)
print(f"Saved submission_best_gbm_{best_model_name}.csv")


# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.preprocessing import StandardScaler
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import make_scorer, roc_auc_score
# import xgboost as xgb
# import lightgbm as lgb
# import catboost as cb
# print(xgb.__version__)
# # === Load and preprocess data ===
# train = pd.read_csv('train.csv')
# test = pd.read_csv('testdata_nolabels.csv')

# X = train.drop(columns=['ID', 'class']).values
# y = train['class'].values
# X_test = test.drop(columns=['ID']).values
# test_ids = test['ID']

# # === Preprocessing ===
# imputer = SimpleImputer().fit(X)
# X = imputer.transform(X)
# X_test = imputer.transform(X_test)

# scaler = StandardScaler().fit(X)
# X = scaler.transform(X)
# X_test = scaler.transform(X_test)

# # === Train/Val Split ===
# X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# # === Scorer ===
# def macro_auc(y_true, y_prob):
#     return roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr')

# auc_scorer = make_scorer(macro_auc, needs_proba=True)

# # === Parameter grid ===
# param_grid = {
#     'learning_rate': [0.05, 0.1],
#     'max_depth': [3, 5],
#     'n_estimators': [100, 200]
# }

# # === Model configs ===
# models = {
#     'xgb': xgb.XGBClassifier(objective='multi:softprob', num_class=3, use_label_encoder=False, verbosity=0),
#     'lgb': lgb.LGBMClassifier(objective='multiclass', num_class=3, verbose=-1),
#     'cat': cb.CatBoostClassifier(loss_function='MultiClass', verbose=0)
# }

# # === Grid search for each model ===
# best_auc = -1
# best_model_name = None
# best_model_instance = None
# best_test_probs = None

# for model_name, model in models.items():
#     print(f"🔍 Grid searching: {model_name.upper()}")

#     # Don't use model.get_params()
#     if model_name == 'xgb':
#         clf = xgb.XGBClassifier(objective='multi:softprob', num_class=3, use_label_encoder=False, verbosity=0)
#     elif model_name == 'lgb':
#         clf = lgb.LGBMClassifier(objective='multiclass', num_class=3, verbose=-1)
#     elif model_name == 'cat':
#         clf = cb.CatBoostClassifier(loss_function='MultiClass', verbose=0)
    
#     grid = GridSearchCV(clf, param_grid, scoring=auc_scorer, cv=3, n_jobs=-1)
#     grid.fit(X_train, y_train)

#     val_probs = grid.predict_proba(X_val)
#     val_auc = roc_auc_score(y_val, val_probs, average='macro', multi_class='ovr')

#     if val_auc > best_auc:
#         best_auc = val_auc
#         best_model_name = model_name
#         best_model_instance = grid.best_estimator_
#         best_test_probs = grid.predict_proba(X_test)

# print(f"\n✅ Best Model: {best_model_name.upper()} | Val AUC: {best_auc:.4f}")

# # === Save Kaggle submission ===
# submission = pd.DataFrame({
#     'ID': test_ids,
#     'class_0': best_test_probs[:, 0],
#     'class_1': best_test_probs[:, 1],
#     'class_2': best_test_probs[:, 2],
# })
# submission.to_csv(f'submission_best_gbm_{best_model_name}_grid.csv', index=False)
# print(f"📄 Saved submission_best_gbm_{best_model_name}_grid.csv")