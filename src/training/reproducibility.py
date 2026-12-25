import platform
import random
import subprocess
import sys

import numpy as np
import torch
import torch.version


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    _ = torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment_text(device: torch.device) -> str:
    packages = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    cuda = torch.version.cuda or "none"
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    return (
        f"Python: {platform.python_version()}\n"
        f"PyTorch: {torch.__version__}\n"
        f"CUDA: {cuda}\nGPU: {gpu}\n\n{packages}"
    )
