import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from tqdm import tqdm  # for progress bars

# === 1. Load Data ===
print("=== Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('testdata_nolabels.csv')

X = train.drop(columns=['ID', 'class'])
y = train['class']
X_test = test.drop(columns=['ID'])
test_ids = test['ID']

# === 2. Preprocessing ===
print("=== Preprocessing...")
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()

X_imputed = imputer.fit_transform(X)
X_test_imputed = imputer.transform(X_test)

X_scaled = scaler.fit_transform(X_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# === 3. Train/Val Split ===
print("=== Splitting data into train/val sets...")
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# === 4. Device Configuration ===
if torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# === 5. Prepare PyTorch Tensors and Datasets ===
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.long)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

# === 6. Define Neural Network ===
class SimpleNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNN, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

model = SimpleNN(input_dim=38, output_dim=3).to(device)

# === 7. Training Setup ===
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
epochs = 30

# === 8. Training Loop with Progress Bar ===
print("=== Training model...")
model.train()
for epoch in range(epochs):
    total_loss = 0
    print(f"Epoch [{epoch+1}/{epochs}]")
    for batch_x, batch_y in tqdm(train_loader, desc="Training", leave=False):
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    print(f"Loss: {total_loss:.4f}")

# === 9. Evaluation on validation set ===
print("=== Evaluating on validation set...")
model.eval()
with torch.no_grad():
    val_outputs = model(X_val_tensor.to(device))
    val_probs = torch.softmax(val_outputs, dim=1).cpu().numpy()

val_auc = roc_auc_score(y_val, val_probs, multi_class='ovr', average='macro')
print(f"Validation AUC: {val_auc:.4f}")

# === 10. Retrain on full training set with Progress Bar ===
print("=== Retraining on full training set...")
X_full_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_full_tensor = torch.tensor(y.values, dtype=torch.long)
full_dataset = TensorDataset(X_full_tensor, y_full_tensor)
full_loader = DataLoader(full_dataset, batch_size=512, shuffle=True)

model = SimpleNN(38, 3).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.01)

model.train()
for epoch in range(epochs):
    total_loss = 0
    print(f"[Full Train] Epoch [{epoch+1}/{epochs}]")
    for batch_x, batch_y in tqdm(full_loader, desc="Full Train", leave=False):
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Loss: {total_loss:.4f}")

# === 11. Predict on test set ===
print("=== Predicting on test set and saving submission...")
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_tensor.to(device))
    test_probs = torch.softmax(test_outputs, dim=1).cpu().numpy()

submission = pd.DataFrame({
    'ID': test_ids,
    'Class0': test_probs[:, 0],
    'Class1': test_probs[:, 1],
    'Class2': test_probs[:, 2],
})
submission.to_csv('submission_pytorch_logreg.csv', index=False)
print("Submission saved as 'submission_pytorch_logreg.csv'")