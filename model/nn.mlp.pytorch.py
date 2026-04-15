import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ---------------------
# 1. Load & Inspect
# ---------------------
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("testdata_nolabels.csv")

# correlation heatmap
plt.figure(figsize=(12,10))
sns.heatmap(train_df.drop(columns=["ID"]).corr(), cmap="coolwarm", center=0)
plt.title("Feature Correlation")
plt.savefig("correlation_heatmap.png")
plt.close()

# class distribution bar chart
counts = train_df["class"].value_counts().sort_index()
plt.figure()
counts.plot(kind="bar")
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.savefig("class_distribution.png")
plt.close()

# ---------------------
# 2. Prepare arrays
# ---------------------
X = train_df.drop(columns=["ID","class"]).values
y = train_df["class"].values
X_test = test_df.drop(columns=["ID"]).values
ids_test = test_df["ID"].values

# impute & scale
imputer = SimpleImputer(strategy="mean").fit(X)
X       = imputer.transform(X)
X_test  = imputer.transform(X_test)

scaler  = StandardScaler().fit(X)
X       = scaler.transform(X)
X_test  = scaler.transform(X_test)

# train/val split
X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# to torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
X_tr_t   = torch.tensor(X_tr,   dtype=torch.float32, device=device)
y_tr_t   = torch.tensor(y_tr,   dtype=torch.long,    device=device)
X_val_t  = torch.tensor(X_val,  dtype=torch.float32, device=device)
y_val_t  = torch.tensor(y_val,  dtype=torch.long,    device=device)
X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

# ---------------------
# 3. Model definition
# ---------------------
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout=0.0, use_bn=False):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 3))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

# ---------------------
# 4. Training function
# ---------------------
def train_eval(params):
    hidden_dims, lr, dropout, use_bn = params
    model = MLP(input_dim=X_tr.shape[1],
                hidden_dims=hidden_dims,
                dropout=dropout,
                use_bn=use_bn).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader    = DataLoader(TensorDataset(X_tr_t, y_tr_t),
                           batch_size=512, shuffle=True)
    
    # train for fixed epochs
    for epoch in range(20):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            optimizer.step()
    
    # eval on val
    model.eval()
    with torch.no_grad():
        logits = model(X_val_t)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
    auc = roc_auc_score(y_val, probs, multi_class="ovr", average="macro")
    return auc, model

# ---------------------
# 5. Hyperparameter grid
# ---------------------
grid = {
    "hidden_dims": [ [64], [128], [64,64] ],
    "lr":          [1e-3, 5e-4],
    "dropout":     [0.0, 0.3],
    "use_bn":      [False, True]
}

all_params = list(product(
    grid["hidden_dims"],
    grid["lr"],
    grid["dropout"],
    grid["use_bn"]
))

best_auc   = -1.0
best_params= None
best_model = None

print("Starting grid search...")
for params in all_params:
    auc, model = train_eval(params)
    print(f"Params={params} → Val AUC={auc:.4f}")
    if auc > best_auc:
        best_auc    = auc
        best_params = params
        best_model  = model

print("Best:", best_params, "AUC=", best_auc)

# ---------------------
# 6. Retrain on full train
# ---------------------
# rebuild dataloader on full train
X_all_t = torch.tensor(X, dtype=torch.float32, device=device)
y_all_t = torch.tensor(y, dtype=torch.long,    device=device)
full_loader = DataLoader(TensorDataset(X_all_t, y_all_t),
                         batch_size=512, shuffle=True)

# re-instantiate best
hidden_dims, lr, dropout, use_bn = best_params
final_model = MLP(input_dim=X.shape[1],
                  hidden_dims=hidden_dims,
                  dropout=dropout,
                  use_bn=use_bn).to(device)
opt = optim.Adam(final_model.parameters(), lr=lr)
crit= nn.CrossEntropyLoss()

for epoch in range(20):
    final_model.train()
    for xb, yb in full_loader:
        opt.zero_grad()
        loss = crit(final_model(xb), yb)
        loss.backward()
        opt.step()

# ---------------------
# 7. Predict & submit
# ---------------------
final_model.eval()
with torch.no_grad():
    logits = final_model(X_test_t)
    probs  = torch.softmax(logits, dim=1).cpu().numpy()

submission = pd.DataFrame({
    "ID":     ids_test,
    "Class0": probs[:,0],
    "Class1": probs[:,1],
    "Class2": probs[:,2]
})
submission.to_csv("submission_pytorch_best_nn.csv", index=False)
print("Saved submission_pytorch_best_nn.csv")