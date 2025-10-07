import numpy as np
import pandas as pd
import os
import joblib


def set_seed(seed: int = 42):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)

def load_pickle(path):
    return joblib.load(path)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
