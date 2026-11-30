import torch.nn as nn
import torch
from transformers import Trainer
from steerable.emotion_vector_utils import EmotionAttributeDecoder, NUM_EMOTION_ATTRS
from steerable.alignment_function_utils import BaseAlignmentFunction
import random
import numpy as np

## This model is trained to correctly choose between n options
class SteerablePluralismModel(nn.Module):
    def __init__(self, feature_extractor, max_length, sample_rate, hidden_dim):
        super(SteerablePluralismModel, self).__init__()
        self.input_dim = int(max_length) * sample_rate
        self.hidden_dim = hidden_dim
        
        self.emotion_vector_model = EmotionAttributeDecoder(self.input_dim, self.hidden_dim)
        self.alignment_function = BaseAlignmentFunction(NUM_EMOTION_ATTRS)
        self.feature_extractor = feature_extractor
        
    def forward(
        self,
        options,
        context_chosen,
        context_rejected
    ):
        B = context_chosen.shape[0]

        fns = []
        for b in range(B):
          ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
          context_attr_vectors = torch.stack([self.emotion_vector_model(chosen) for chosen in context_chosen[b]]).to(device)
          z = torch.mean(context_attr_vectors, dim=0)
          print(f"z ({z.shape}): {z}")
          
          options_attr_vectors = torch.stack([self.emotion_vector_model(item) for item in options[b]])
          fn = self.alignment_function(options_attr_vectors, torch.stack([z, z]))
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

        n_samples = len(input_ids_chosen)
    
        context_ids_chosen = inputs["context_ids_chosen"]
        context_ids_rejected = inputs["context_ids_rejected"]

        chosen_input_np = [a.numpy() for a in input_ids_chosen]
        rejected_input_np = [a.numpy() for a in input_ids_rejected]

        embeddings_chosen = model.feature_extractor(
            chosen_input_np,
            sampling_rate=SAMPLE_RATE,
            pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )["input_values"].to(device)
        embeddings_rejected = model.feature_extractor(
            rejected_input_np,
            sampling_rate=SAMPLE_RATE,
            pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )["input_values"].to(device)

        options = torch.stack([embeddings_chosen, embeddings_rejected], dim=1)

        n_contexts = len(context_ids_chosen)
        context_chosen_np = [[a.detach().cpu().numpy() for a in c] for c in context_ids_chosen]
        context_rejected_np = [[a.detach().cpu().numpy() for a in c] for c in context_ids_rejected]

        context_embeddings_chosen = []
        context_embeddings_rejected = []
        for i in range(len(context_chosen_np)):
            context_embeddings_chosen.append(
                model.feature_extractor(
                    context_chosen_np[i],
                    sampling_rate=SAMPLE_RATE,
                    max_length=MAX_LENGTH,
                    pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                    padding=True,
                    return_tensors="pt"
                )["input_values"].to(device)
            )
            context_embeddings_rejected.append(
                model.feature_extractor(
                    context_rejected_np[i],
                    sampling_rate=SAMPLE_RATE,
                    max_length=MAX_LENGTH,
                    pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                    padding=True,
                    return_tensors="pt"
                )["input_values"].to(device)
            )
        
        context_embeddings_chosen = torch.stack(context_embeddings_chosen)
        context_embeddings_rejected = torch.stack(context_embeddings_rejected)

        fns = model(options, context_embeddings_chosen, context_embeddings_rejected)
        
        return self.accuracy(fns[:, 0], fns[:, 1])





