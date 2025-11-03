# src/train_amp.py
import pandas as pd
import torch
from torch import nn, optim
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib, os

# 1️⃣ Load data
train = pd.read_parquet("data/train.parquet")
val   = pd.read_parquet("data/val.parquet")

target_col = "delayed"
y_train = train[target_col].values
y_val   = val[target_col].values

cat_cols = ["line_id", "station_id", "direction", "weekday"]
num_cols = ["headway_sec", "temp_c", "precip_mm", "is_rush_hour"]

# 2️⃣ Encode / scale
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
scaler = StandardScaler()

X_train_cat = ohe.fit_transform(train[cat_cols])
X_val_cat   = ohe.transform(val[cat_cols])

X_train_num = scaler.fit_transform(train[num_cols])
X_val_num   = scaler.transform(val[num_cols])

import numpy as np
X_train = np.hstack([X_train_cat, X_train_num])
X_val   = np.hstack([X_val_cat, X_val_num])

print("Train shape:", X_train.shape, "Val shape:", X_val.shape)

# 3️⃣ Save encoders for later inference
os.makedirs("artifacts", exist_ok=True)
joblib.dump(ohe, "artifacts/encoder.joblib")
joblib.dump(scaler, "artifacts/scaler.joblib")

# 4️⃣ Build model
in_features = X_train.shape[1]
model = nn.Sequential(
    nn.Linear(in_features, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

# 5️⃣ Training setup
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = optim.Adam(model.parameters(), lr=1e-3)
scaler = GradScaler()              # for AMP

# Convert numpy → torch
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_val_t   = torch.tensor(X_val, dtype=torch.float32)
y_val_t   = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

# 6️⃣ Train loop (AMP)
EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    opt.zero_grad()

    with autocast():                           # forward in mixed precision
        logits = model(X_train_t.to(device))
        loss = loss_fn(logits, y_train_t.to(device))

    scaler.scale(loss).backward()              # scaled backprop
    scaler.step(opt)
    scaler.update()

    # Validation
    model.eval()
    with torch.no_grad(), autocast():
        preds = torch.sigmoid(model(X_val_t.to(device)))
        val_loss = loss_fn(preds, y_val_t.to(device))
        val_acc = ((preds > 0.5) == y_val_t.to(device)).float().mean().item()

    print(f"Epoch {epoch+1}/{EPOCHS} | TrainLoss {loss.item():.4f} | "
          f"ValLoss {val_loss.item():.4f} | ValAcc {val_acc:.3f}")

# 7️⃣ Save model
torch.save(model.state_dict(), "artifacts/model.pt")
print("✅ Training complete. Model saved to artifacts/model.pt")
