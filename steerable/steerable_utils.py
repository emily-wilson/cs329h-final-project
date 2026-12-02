import torch.nn as nn
import torch
from transformers import Trainer
from utils.data_utils import select_contexts, process_data_for_steerable_inference

device = "cuda:0" if torch.cuda.is_available() else "cpu"


def get_alignment_scores(
    features,
    audio_df,
    num_contexts,
):
    features_with_contexts = select_contexts(features, num_contexts)

    # all_audio_keys = [k[0] for k in features["audio_a_key"] + features["audio_b_key"]]
    # all_audio_keys.extend([k for s in features_with_contexts["context_chosen_audio_keys"] for k in s])
    # all_audio_keys.extend([k for s in features_with_contexts["context_rejected_audio_keys"] for k in s])

    # audio_keys = set(all_audio_keys)
    # print("audio keys", audio_keys)
    # filtered_audio = audio.filter(lambda a: a["audio_key"] in audio_keys)

    processed_features = process_data_for_steerable_inference(features_with_contexts, audio_df)
    print(processed_features)

    fns = []
    for b in range(len(features)):
        ## Right now this only considers the chosen examples, should we incorporate the rejected examples also?
        z = torch.mean(context_ids_chosen[b], dim=0)

        options_attr_vectors = torch.stack([chosen_input_ids[b], rejected_input_ids[b]])
        fn = torch.cosine_similarity(options_attr_vectors, torch.stack([z, z]))
        fns.append(fn)

    fns = torch.stack(fns)

    return fns
