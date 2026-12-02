import torch.nn as nn
import torch
from transformers import Trainer
from utils.data_utils import select_contexts, process_data_for_steerable_inference

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def get_and_filter_contexts(features, num_contexts):
    features_with_contexts = select_contexts(features, num_contexts)
    
    if len(features["chosen_audio_key"]) != len(features_with_contexts["chosen_audio_key"]):
        return None

    return features_with_contexts

def get_alignment_scores(
    features,
    audio_df,
):
    processed_features = process_data_for_steerable_inference(features, audio_df)
    
    context_features_chosen = processed_features["context_features_chosen"]
    features_chosen = processed_features["chosen_features"]
    features_rejected = processed_features["rejected_features"]

    fns = []
    for b in range(len(features_chosen)):
        ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
        chosen_features = torch.squeeze(context_features_chosen[b])
        if len(chosen_features.shape) == 1:
            ## single context example case
            z = chosen_features
        else:
            z = torch.mean(chosen_features, dim=0)

        chosen_fn = torch.linalg.vector_norm(torch.squeeze(features_chosen[b]) - z)
        rejected_fn = torch.linalg.vector_norm(torch.squeeze(features_rejected[b]) - z)
        fns.append(torch.tensor([chosen_fn, rejected_fn]))

    fns = torch.stack(fns)
    print("fns ", fns)

    return {
        "fns_chosen": fns[:, 0].flatten(),
        "fns_rejected": fns[:, 1].flatten()
    }
