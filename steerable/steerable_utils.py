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
        self.emotion_vector_model = EmotionAttributeDecoder(max_length * sample_rate, hidden_dim)
        self.alignment_function = BaseAlignmentFunction(NUM_EMOTION_ATTRS)
        self.feature_extractor = feature_extractor
        self.input_dim = max_length * sample_rate
        self.hidden_dim = hidden_dim
        
    def forward(
        self,
        options,
        context_chosen,
        context_rejected
    ):
        B = context_chosen.shape[0]

        print(f"context chosen: {context_chosen.shape}")
        print(f"input dim X hidden dim shape: {self.input_dim}, {self.hidden_dim}")
        ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
        context_attr_vectors = torch.tensor([self.emotion_vector_model(chosen) for chosen in context_chosen])
        z = torch.mean(context_attr_vectors, dim=1)

        n_options = len(options)
        options_attr_vectors = torch.tensor([self.emotion_vector_model(item) for item in options])
        fn = self.alignment_function(options_attr_vectors, torch.stack([z * n_options]))
        return fn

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

        chosen_input_np = input_ids_chosen.detach().cpu().numpy()
        rejected_input_np = input_ids_rejected.detach().cpu().numpy()
        print(f"chosen input ids shape: {input_ids_chosen.shape}")
        ## Input tensors are already padded so we can probably tokenize separately
        embeddings_chosen = torch.tensor(model.feature_extractor([chosen_input_np[i, :] for i in range(chosen_input_np.shape[0])], sampling_rate=inputs["sr"])["input_values"])
        embeddings_rejected = torch.tensor(model.feature_extractor([rejected_input_np[i, :] for i in range(rejected_input_np.shape[0])], sampling_rate=inputs["sr"])["input_values"])
        print(f"embeddings shape: {embeddings_chosen.shape}")

        chosen_ind = random.randint(0, 1)
        options = [embeddings_chosen, embeddings_rejected] if chosen_ind == 0 else [embeddings_rejected, embeddings_chosen]

        n_contexts = len(context_ids_chosen)
        print(f"chosen context ids shape: {context_ids_chosen}")
        context_chosen_np = context_ids_chosen.detach().cpu().numpy()
        context_rejected_np = context_ids_rejected.detach().cpu().numpy()

        context_embeddings_chosen = []
        context_embeddings_rejected = []
        for i in range(context_chosen_np.shape[0]):
            context_embeddings_chosen.append(torch.tensor(model.feature_extractor([context_chosen_np[i, c, :] for c in range(context_chosen_np.shape[1])], sampling_rate=inputs["sr"])["input_values"]))
            context_embeddings_rejected.append(torch.tensor(model.feature_extractor([context_rejected_np[i, c, :] for c in range(context_rejected_np.shape[1])], sampling_rate=inputs["sr"])["input_values"]))
        
        context_embeddings_chosen = torch.stack(context_embeddings_chosen)
        context_embeddings_rejected = torch.stack(context_embeddings_rejected)

        print(f"context embeddings shape: {context_embeddings_chosen.shape}")
        fns = model(options, context_embeddings_chosen, context_embeddings_rejected)
        assert fns.shape() == (2, 1)

        max_ind = torch.argmax(fns, dim=1)
        return 





