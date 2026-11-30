from dataclasses import dataclass
import numpy as np

def compute_metrics(eval_preds):
    print(f"eval preds: {eval_preds}")
    return