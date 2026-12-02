from dataclasses import dataclass
import numpy as np
import torch

def accuracy(fn_chosen, fn_rejected):
    return torch.mean((fn_chosen > fn_rejected).float())

def compute_metrics(eval_preds):
    print(f"eval preds: {eval_preds}")
    predictions = eval_preds["predicted"]
    return