import torch.nn as nn
import torch
from transformers import Trainer
from utils.data_utils import select_contexts, process_data_for_steerable_inference

device = "cuda:0" if torch.cuda.is_available() else "cpu"


def get_alignment_scores(
    features,
    audio_df,
    num_contexts,
    batch_size
):
    features_with_contexts = select_contexts(features, num_contexts)

    processed_features = process_data_for_steerable_inference(features_with_contexts, audio_df)

    context_features_chosen = processed_features["context_features_chosen"]
    features_chosen = processed_features["chosen_features"]
    features_rejected = processed_features["rejected_features"]

    if len(features_chosen) != batch_size:
        return None

    fns = []
    for b in range(len(features_chosen)):
        ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
        z = torch.mean(torch.squeeze(context_features_chosen[b]), dim=0)

        options_attr_vectors = torch.stack([torch.squeeze(features_chosen[b]), torch.squeeze(features_rejected[b])])
        fn = torch.cosine_similarity(options_attr_vectors, torch.stack([z, z]))
        fns.append(fn)

    print(fns)
    fns = torch.stack(fns)
    return {
        "fns_chosen": fns[:, 0],
        "fns_rejected": fns[:, 1]
    }
