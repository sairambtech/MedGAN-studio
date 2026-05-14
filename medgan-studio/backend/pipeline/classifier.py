import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score

from .config import DEVICE, IMG_SIZE


# ─── Model ────────────────────────────────────────────────────────────────────

class SmallCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1,   32,  3, 2, 1), nn.BatchNorm2d(32),  nn.ReLU(True),
            nn.Conv2d(32,  64,  3, 2, 1), nn.BatchNorm2d(64),  nn.ReLU(True),
            nn.Conv2d(64,  128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.f(x)


# ─── Transform ────────────────────────────────────────────────────────────────

_tf = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


# ─── Train ────────────────────────────────────────────────────────────────────

def train_classifier(
    df_train, images_dir_map, class_to_idx,
    epochs=5, batch_size=32, lr=1e-3, log_callback=None
):
    class _DS(Dataset):
        def __init__(self, df):
            self.df = df.reset_index(drop=True)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            r    = self.df.iloc[i]
            base = images_dir_map[r["source"]]
            if r["source"] == "synth":
                p = Path(base) / r["class_label"] / r["image_name"]
            else:
                p = Path(base) / r["image_name"]
            return _tf(Image.open(p).convert("L")), class_to_idx[r["class_label"]]

    loader = DataLoader(
        _DS(df_train), batch_size=batch_size,
        shuffle=True, num_workers=0
    )
    model = SmallCNN(n_classes=len(class_to_idx)).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x = x.to(DEVICE); y = y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        if log_callback:
            log_callback(f"  Classifier epoch {ep}/{epochs}")

    return model


# ─── Evaluate ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_classifier(model, df_test, images_dir, class_to_idx, batch_size=32):
    class _DS(Dataset):
        def __init__(self, df):
            self.df = df.reset_index(drop=True)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            r = self.df.iloc[i]
            p = Path(images_dir) / r["image_name"]
            return _tf(Image.open(p).convert("L")), class_to_idx[r["class_label"]]

    loader = DataLoader(
        _DS(df_test), batch_size=batch_size,
        shuffle=False, num_workers=0
    )
    model.eval()
    ys, ps, probs = [], [], []

    for x, y in loader:
        x      = x.to(DEVICE)
        logits = model(x)
        prob   = F.softmax(logits, dim=1).cpu().numpy()
        ys.extend(y.numpy().tolist())
        ps.extend(prob.argmax(1).tolist())
        probs.extend(prob.tolist())

    ys    = np.array(ys)
    ps    = np.array(ps)
    probs = np.array(probs)
    acc   = float(accuracy_score(ys, ps))
    auroc = float("nan")

    if probs.shape[1] == 2 and len(set(ys.tolist())) == 2:
        try:
            auroc = float(roc_auc_score(ys, probs[:, 1]))
        except Exception:
            pass

    return {"accuracy": acc, "auroc": auroc, "n_test": int(len(ys))}