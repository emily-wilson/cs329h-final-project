import torch.nn as nn
import torch
from transformers import Trainer
from steerable.emotion_vector_utils import EmotionAttributeDecoder, NUM_EMOTION_ATTRS
from steerable.alignment_function_utils import BaseAlignmentFunction
import random
from utils.data_utils import SAMPLE_RATE, MAX_LENGTH
import numpy as np

device = "cuda:0" if torch.cuda.is_available() else "cpu"

## This model is trained to correctly choose between n options
class SteerablePluralismModel(nn.Module):
    def __init__(self, max_length, sample_rate, hidden_dim):
        super(SteerablePluralismModel, self).__init__()
        self.input_dim = int(max_length) * sample_rate
        self.hidden_dim = hidden_dim
        
        self.emotion_vector_model = EmotionAttributeDecoder(self.input_dim, self.hidden_dim)
        self.alignment_function = BaseAlignmentFunction(NUM_EMOTION_ATTRS)
        
    def forward(
        self,
        chosen_input_ids,
        rejected_input_ids,
        context_ids_chosen,
        context_ids_rejected,
        attention_mask_chosen,
        attention_mask_rejected,
        contexts_attention_mask_chosen,
        contexts_attention_mask_rejected,
        sr
    ):
        B = context_ids_chosen.shape[0]

        fns = []
        for b in range(B):
          ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
        #   context_attr_vectors = torch.stack([self.emotion_vector_model(chosen) for chosen in context_ids_chosen[b]]).to(device)
          print(f"context shape: {context_ids_chosen[b].shape}")
          z = torch.mean(context_ids_chosen[b], dim=0)
          print(z)
          
          options_attr_vectors = torch.stack([chosen_input_ids[b], rejected_input_ids[b]])
          print(f"options shape: {options_attr_vectors.shape}")
          fn = torch.cosine_similarity(options_attr_vectors, torch.stack([z, z]))
          print(f"fn shape: {fn.shape}")
          fns.append(fn)
        
        fns = torch.stack(fns)
        
        return fns

class SteerablePluralismTrainer(Trainer):
    @classmethod
    def per_sample_loss(cls, fn_chosen, fn_rejected):
        return 1.0 if fn_chosen < fn_rejected else 0.0

    def loss(self, fn_chosen, fn_rejected):
        return torch.mean(self.per_sample_loss(fn_chosen, fn_rejected))

    def accuracy(self, fn_chosen, fn_rejected):
        return torch.mean((fn_chosen > fn_rejected).float())

    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
        input_ids_chosen = inputs["chosen_input_ids"]
        input_ids_rejected = inputs["rejected_input_ids"]

        context_ids_chosen = inputs["context_ids_chosen"]
        context_ids_rejected = inputs["context_ids_rejected"]

        fns = model(input_ids_chosen, input_ids_rejected, context_ids_chosen, context_ids_rejected, sr=inputs["sr"])
        
        return torch.sum(fns[:, 1] - fns[:, 0])





