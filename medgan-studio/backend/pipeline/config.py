from pathlib import Path
import random, numpy as np, torch

BASE_DIR  = Path(__file__).resolve().parent.parent.parent
WORKSPACE = BASE_DIR / "workspace"

SUBDIRS = {
    "raw":         WORKSPACE / "raw",
    "processed":   WORKSPACE / "processed",
    "checkpoints": WORKSPACE / "checkpoints",
    "samples":     WORKSPACE / "samples",
    "exports":     WORKSPACE / "exports",
    "reports":     WORKSPACE / "reports",
}

for p in [WORKSPACE, *SUBDIRS.values()]:
    p.mkdir(parents=True, exist_ok=True)

IMG_SIZE       = 256
SEED           = 42
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg"}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")