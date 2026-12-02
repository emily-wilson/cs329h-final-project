from dataclasses import dataclass
import numpy as np
import torch

def accuracy(fn_chosen, fn_rejected):
    return torch.mean(torch.gt(fn_chosen, fn_rejected).float())