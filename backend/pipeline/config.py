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

# ── Device Detection: Prefer Intel XPU, fallback to CPU ──────────────────────
def _get_device():
    """
    Detect and select device: Intel XPU > CPU
    Tries to import Intel Extension for PyTorch for XPU support.
    """
    # Try to enable Intel Extension for PyTorch if available
    try:
        import intel_extension_for_pytorch  # type: ignore  # noqa: F401
        if torch.xpu.is_available():
            device = torch.device("xpu:0")
            torch.xpu.manual_seed_all(SEED)
            return device, True
    except (ImportError, RuntimeError, AttributeError):
        # Intel extension not available or XPU not detected
        pass
    
    # Fallback to CPU
    device = torch.device("cpu")
    return device, False

DEVICE, XPU_AVAILABLE = _get_device()

def log_device_info():
    """Log device information at startup."""
    if XPU_AVAILABLE:
        try:
            import torch.xpu
            gpu_name = torch.xpu.get_device_name(0) if hasattr(torch.xpu, 'get_device_name') else "Intel Arc GPU"
            return f"Using Intel XPU (GPU: {gpu_name})"
        except Exception:
            return "Using Intel XPU"
    else:
        return "Using CPU (Intel XPU not available)"