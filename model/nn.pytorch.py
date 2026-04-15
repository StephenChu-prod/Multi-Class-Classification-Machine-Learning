import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from itertools import product

# === Load and preprocess data ===
train = pd.read_csv('train.csv')
test = pd.read_csv('testdata_nolabels.csv')

X = train.drop(columns=['ID', 'class']).values
y = train['class'].values
X_test = test.drop(columns=['ID']).values
test_ids = test['ID']

# Impute and scale
imputer = SimpleImputer().fit(X)
X = imputer.transform(X)
X_test = imputer.transform(X_test)

scaler = StandardScaler().fit(X)
X = scaler.transform(X)
X_test = scaler.transform(X_test)

# Train-val split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y)

# Torch tensors
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# === MLP Model Definition ===
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=3, dropout=0.0, batch_norm=False):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# === Training and Evaluation Function ===
def train_and_eval(hidden_dim, lr, dropout, batch_norm, epochs=20, batch_size=512):
    model = MLP(input_dim=X.shape[1], hidden_dim=hidden_dim, dropout=dropout, batch_norm=batch_norm).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(X_train_tensor.size(0))
        for i in range(0, X_train_tensor.size(0), batch_size):
            idx = permutation[i:i+batch_size]
            bx = X_train_tensor[idx].to(device)
            by = y_train_tensor[idx].to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor.to(device))
        val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_auc = roc_auc_score(y_val, val_probs, average='macro', multi_class='ovr')
    return val_auc, model

# === Grid Search ===
param_grid = {
    'hidden_dim': [64, 128],
    'lr': [1e-3, 5e-4],
    'dropout': [0.0, 0.3],
    'batch_norm': [False, True],
}

best_score = -1
best_params = None
best_model = None

print("🔍 Starting grid search...")
for hidden_dim, lr, dropout, batch_norm in product(*param_grid.values()):
    print(f"Testing: hidden_dim={hidden_dim}, lr={lr}, dropout={dropout}, batch_norm={batch_norm}")
    val_auc, model = train_and_eval(hidden_dim, lr, dropout, batch_norm)
    print(f" → Val AUC: {val_auc:.4f}")
    if val_auc > best_score:
        best_score = val_auc
        best_params = (hidden_dim, lr, dropout, batch_norm)
        best_model = model

print("\nBest hyperparameters:")
print(f"hidden_dim={best_params[0]}, lr={best_params[1]}, dropout={best_params[2]}, batch_norm={best_params[3]}")
print(f"Best Validation AUC: {best_score:.4f}")

# === Predict on test set with best model ===
best_model.eval()
with torch.no_grad():
    test_logits = best_model(X_test_tensor.to(device))
    test_probs = torch.softmax(test_logits, dim=1).cpu().numpy()

# === Save Kaggle submission ===
submission = pd.DataFrame({
    'ID': test_ids,
    'class_0': test_probs[:, 0],
    'class_1': test_probs[:, 1],
    'class_2': test_probs[:, 2],
})
submission.to_csv('submission_pytorch_nn.csv', index=False)
print("Saved submission_pytorch_nn.csv")