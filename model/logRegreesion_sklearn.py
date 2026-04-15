import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, make_scorer
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import itertools

# === Step 1: Load Data ===
train = pd.read_csv('train.csv')
test = pd.read_csv('testdata_nolabels.csv')

X = train.drop(columns=['ID', 'class'])
y = train['class']
X_test = test.drop(columns=['ID'])
test_ids = test['ID']

# === Step 2: Optional EDA ===
# 2.1 Correlation matrix
plt.figure(figsize=(12, 10))
corr_matrix = X.corr()
sns.heatmap(corr_matrix, cmap='coolwarm', annot=False, fmt='.2f')
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# 2.2 Class distribution
class_counts = y.value_counts().sort_index()
print("Class Distribution:\n", class_counts)
class_counts.plot(kind='bar')
plt.title("Class Distribution in Training Set")
plt.xlabel("Class")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# === Step 3: Define custom scoring ===
def multiclass_auc_score(y_true, y_proba, average="macro"):
    return roc_auc_score(y_true, y_proba, multi_class="ovr", average=average)

custom_auc_scorer = make_scorer(multiclass_auc_score, needs_proba=True)

# === Step 4: Split Data ===
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# === Step 5: Build Pipeline ===
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('clf', LogisticRegression(
        multi_class='ovr',
        solver='lbfgs',
        max_iter=500,
        class_weight='balanced'  # Handle class imbalance
    ))
])

# === Step 6: Define param grid ===
param_grid = {
    'clf__C': np.logspace(-2, 2, 20)
}

# === Step 7: GridSearchCV with tqdm ===
# Custom GridSearchCV class with tqdm progress bar
class GridSearchCVWithTqdm(GridSearchCV):
    def _run_search(self, evaluate_candidates):
        total = len(list(itertools.product(*self.param_grid.values())))
        with tqdm(total=total, desc="Grid Search Progress") as pbar:
            def wrapped(candidate_params):
                pbar.update()
                return evaluate_candidates(candidate_params)
            return super()._run_search(wrapped)

grid = GridSearchCVWithTqdm(
    estimator=pipeline,
    param_grid=param_grid,
    cv=10,
    scoring=custom_auc_scorer,
    verbose=0,
    n_jobs=-1
)

print("=== Running Grid Search ===")
grid.fit(X_train, y_train)

# === Step 8: Evaluate on Validation Set ===
y_val_proba = grid.predict_proba(X_val)
val_auc = roc_auc_score(y_val, y_val_proba, multi_class='ovr', average='macro')
print("Best parameters:", grid.best_params_)
print(f"Validation AUC: {val_auc:.4f}")

# === Step 9: Retrain on Full Data ===
final_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('clf', LogisticRegression(
        C=grid.best_params_['clf__C'],
        penalty='l2',
        solver='lbfgs',
        multi_class='ovr',
        max_iter=500,
        class_weight='balanced'
    ))
])

final_pipeline.fit(X, y)

# === Step 10: Predict on Test Set ===
X_test_pred = final_pipeline.predict_proba(X_test)
submission = pd.DataFrame({
    'ID': test_ids,
    'Class0': X_test_pred[:, 0],
    'Class1': X_test_pred[:, 1],
    'Class2': X_test_pred[:, 2]
})
submission.to_csv('submission_sklearn_logreg.csv', index=False)
print("Saved submission as 'submission_sklearn_logreg.csv'")