from datasets import load_dataset, Dataset
import random
from dataclasses import dataclass
import torch
import librosa
import polars as pl
import soundfile as sf
import io

from pathlib import Path

MAX_LENGTH = 15.0
SAMPLE_RATE = 16_000
ROOT = Path(__file__).resolve().parent.parent

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def get_audio_array(audio_key, audios_df):
    audio_obj = audios_df[(audio_key[0],)]
    audio, _ = sf.read(io.BytesIO(audio_obj["audio"][0]["bytes"]), dtype='float32')
    audio = torch.tensor(librosa.resample(audio, orig_sr=audio_obj["sample_rate"][0], target_sr=SAMPLE_RATE))

    return audio

def get_audio_features(audio_key, audios_df):
    audio_obj = audios_df[(audio_key,)]

    return torch.squeeze(torch.tensor(audio_obj["audio_features"].to_list()))

def get_contexts(feature, num_contexts, audios_df, use_feats = False):
    all_chosen_contexts = feature["context_chosen_audio_keys"]
    all_rejected_contexts = feature["context_rejected_audio_keys"]

    all_chosen_contexts = [x for x in all_chosen_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]
    all_rejected_contexts = [x for x in all_rejected_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]

    if len(all_chosen_contexts) < num_contexts or len(all_rejected_contexts) < num_contexts:
        return None, None

    chosen_contexts = random.sample(all_chosen_contexts, num_contexts)
    rejected_contexts = random.sample(all_rejected_contexts, num_contexts)

    if not use_feats:
        chosen_audios = [get_audio_array(key, audios_df) for key in chosen_contexts]
        rejected_audios = [get_audio_array(key, audios_df) for key in rejected_contexts]
    else:
        chosen_audios = [get_audio_features(key[0], audios_df) for key in chosen_contexts]
        rejected_audios = [get_audio_features(key[0], audios_df) for key in rejected_contexts]
        
    return chosen_audios, rejected_audios

def get_contexts_spread(chosen_contexts, rejected_contexts, chosen_audio_key, rejected_audio_key, num_contexts):
    all_chosen_contexts = chosen_contexts
    all_rejected_contexts = rejected_contexts

    all_chosen_contexts = [x[0] for x in all_chosen_contexts if x != chosen_audio_key and x != rejected_audio_key]
    all_rejected_contexts = [x[0] for x in all_rejected_contexts if x != chosen_audio_key and x != rejected_audio_key]

    if len(all_chosen_contexts) < num_contexts or len(all_rejected_contexts) < num_contexts:
        return None, None

    chosen_contexts = random.sample(all_chosen_contexts, num_contexts)
    rejected_contexts = random.sample(all_rejected_contexts, num_contexts)

    return chosen_contexts, rejected_contexts

def extract_emotion2vec_features(feature_extractor, batched_features):
    return torch.stack([torch.tensor(f["feats"]) for f in feature_extractor(
        batched_features,
        granularity="utterance",
        extract_embedding=True
    )])

def process_data_for_visualization(features, audio_df):
    audios_chosen = []
    audios_rejected = []
    annotators = features["annotator"]

    chosen_keys = features["chosen_audio_key"]
    rejected_keys = features["rejected_audio_key"]

    for i in range(len(chosen_keys)):
        audios_chosen.append(get_audio_features(chosen_keys[i][0], audio_df))
        audios_rejected.append(get_audio_features(rejected_keys[i][0], audio_df))
    
    return {
        "chosen_features": audios_chosen,
        "rejected_features": audios_rejected,
        "annotator": annotators,
    }

def extract_audio_features(audio_data, feature_extractor, use_feats = True):
    audio_samples = [a.get_all_samples().data.flatten().numpy() for a in audio_data["audio"]]
    audio_samples = [librosa.resample(a, orig_sr=audio_data["sample_rate"][0], target_sr=SAMPLE_RATE) for a in audio_samples]

    all_features = feature_extractor(
        audio_samples,
        granularity="utterance",
        extract_embedding=True
    )

    features = None
    if use_feats:
        features = torch.stack([torch.tensor(f["feats"]) for f in all_features])
    else:
        features = torch.stack([torch.tensor(f["scores"][:-1]) for f in all_features])
  
    return audio_data | {
        "audio_features": features,
    }

def select_contexts(features, num_contexts):
  contexts_chosen_list = []
  contexts_rejected_list = []
  audios_chosen = []
  audios_rejected = []

  contexts_chosen = features["context_chosen_audio_keys"]
  contexts_rejected = features["context_rejected_audio_keys"]
  audio_chosen_keys = features["chosen_audio_key"]
  audio_rejected_keys = features["rejected_audio_key"]

  for i in range(len(contexts_chosen)):
    chosen_contexts, rejected_contexts = get_contexts_spread(contexts_chosen[i], contexts_rejected[i], audio_chosen_keys[i], audio_rejected_keys[i], num_contexts)

    if chosen_contexts is None or rejected_contexts is None:
      continue

    audios_chosen.append(audio_chosen_keys[i])
    audios_rejected.append(audio_rejected_keys[i])
    contexts_chosen_list.append(chosen_contexts)
    contexts_rejected_list.append(rejected_contexts)

  return {
    "context_chosen_audio_keys": contexts_chosen_list,
    "context_rejected_audio_keys": contexts_rejected_list,
    "chosen_audio_key": audios_chosen,
    "rejected_audio_key": audios_rejected,
  }

def process_data_for_steerable_inference(features, audio_df):
    audio_features_chosen = []
    audio_features_rejected = []

    context_features_chosen = []
    context_features_rejected = []

    audio_chosen_keys = features["chosen_audio_key"]
    audio_rejected_keys = features["rejected_audio_key"]
    contexts_chosen = features["context_chosen_audio_keys"]
    contexts_rejected = features["context_rejected_audio_keys"]

    for i in range(len(audio_chosen_keys)):
        audio_features_chosen.append(get_audio_features(audio_chosen_keys[i][0], audio_df))
        audio_features_rejected.append(get_audio_features(audio_rejected_keys[i][0], audio_df))

        context_chosen_keys = [key[0] if isinstance(key, list) else key for key in contexts_chosen[i]]
        context_rejected_keys = [key[0] if isinstance(key, list) else key for key in contexts_rejected[i]]

        context_chosen_audios = torch.stack([get_audio_features(key, audio_df) for key in context_chosen_keys])
        context_rejected_audios = torch.stack([get_audio_features(key, audio_df) for key in context_rejected_keys])
        context_features_chosen.append(context_chosen_audios)
        context_features_rejected.append(context_rejected_audios)

    return {
        "chosen_features": audio_features_chosen,
        "rejected_features": audio_features_rejected,
        "context_features_chosen": context_features_chosen,
        "context_features_rejected": context_features_rejected,
        "sr": SAMPLE_RATE
    }

@dataclass
class DataCollator:
    audios_df: pl.DataFrame
    num_contexts: int = 2

    def __call__(self, features):
        audios_chosen = []
        audios_rejected = []

        contexts_chosen = []
        contexts_rejected = []
        context_lengths = [0]
        for feature in features:
            chosen_audio = get_audio_features(feature["chosen_audio_key"][0], self.audios_df)
            rejected_audio = get_audio_features(feature["rejected_audio_key"][0], self.audios_df)
    
            audios_chosen.append(chosen_audio)
            audios_rejected.append(rejected_audio)
    
            chosen_contexts, rejected_contexts = get_contexts(feature, self.num_contexts, self.audios_df, use_feats=True)
            if chosen_contexts is not None and rejected_contexts is not None:
                chosen_contexts = torch.stack(chosen_contexts)
                rejected_contexts = torch.stack(rejected_contexts)
            
            contexts_chosen.append(chosen_contexts)
            contexts_rejected.append(rejected_contexts)
    
            if chosen_contexts is not None and rejected_contexts is not None:
                context_lengths.append(len(chosen_contexts))
    
        audios_chosen = [audios_chosen[i] for i in range(len(audios_chosen)) if contexts_chosen[i] is not None]
        audios_rejected = [audios_rejected[i] for i in range(len(audios_rejected)) if contexts_rejected[i] is not None]
        contexts_chosen = [contexts_chosen[i] for i in range(len(contexts_chosen)) if contexts_chosen[i] is not None]
        contexts_rejected = [contexts_rejected[i] for i in range(len(contexts_rejected)) if contexts_rejected[i] is not None]
    
        embeddings_chosen = torch.stack(audios_chosen)
        embeddings_rejected = torch.stack(audios_rejected)
    
        context_embeddings_chosen = contexts_chosen
        context_embeddings_rejected = contexts_rejected
    
        context_embeddings_chosen = torch.stack(context_embeddings_chosen)
        context_embeddings_rejected = torch.stack(context_embeddings_rejected)
    
        context_lengths = torch.cumsum(torch.tensor(context_lengths), dim=0)
        seq_start_end = torch.stack(
            [context_lengths[:-1], context_lengths[1:]], dim=1
        )
        
        return {
            "chosen_input_ids": embeddings_chosen,
            "rejected_input_ids": embeddings_rejected,
            "context_ids_chosen": context_embeddings_chosen,
            "context_ids_rejected": context_embeddings_rejected,
            "seq_start_end": seq_start_end,
            "sr": SAMPLE_RATE,
            "return_loss": True
        }

def get_dataset_with_per_category_context(audio_keys: set[str], num_contexts = 2, split="train"):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined",
        split=split,
        token=True,
        num_proc=4
    )

    def filter_response(x):
        return x["audio_a_key"][0] in audio_keys and x["audio_b_key"][0] in audio_keys
    responses = responses.filter(filter_response)

    pairs = load_dataset(
            "datapointai/text-to-speech-human-preferences-315k",
            "pairs",
            split=split,
            token=True,
            num_proc=4,
            columns=["pair_key", "category"]
        )
    pairs_df = pairs.to_polars()
    pairs_df = pairs_df.partition_by("pair_key", as_dict=True)

    def fill_category(sample):
        pair = pairs_df[(sample["pair_key"],)]
        return sample | {
            "category": pair["category"]
        }

    responses = responses.map(fill_category)

    del pairs
    del pairs_df

    responses_df = responses.to_polars()
    def fill_audios(df, chosen):
        return df.with_columns(
            chosen_audio_key = pl.col("audio_a_key") if chosen == "a" else pl.col("audio_b_key"),
            rejected_audio_key = pl.col("audio_b_key") if chosen == "a" else pl.col("audio_a_key")
        )
    responses_df = responses_df.partition_by("chosen", as_dict=True)
    responses_df = pl.concat([fill_audios(responses_df[("a",)], "a"), fill_audios(responses_df[("b", )], "b")])

    responses_df = responses_df.partition_by("annotator", "category")

    def process_annotator(df):
        chosen_audios = df["chosen_audio_key"].to_list()
        rejected_audios = df["rejected_audio_key"].to_list()

        return df.with_columns(
            context_chosen_audio_keys = pl.lit(chosen_audios),
            n_contexts_chosen = len(chosen_audios),
            context_rejected_audio_keys = pl.lit(rejected_audios),
            n_contexts_rejected = len(rejected_audios)
        )

    responses_df = [process_annotator(a) for a in responses_df]

    responses = Dataset.from_polars(pl.concat(responses_df))
    ## note this has to be greater than bc these contexts still include the response's audio also
    responses = responses.filter(lambda r: r["n_contexts_chosen"] > num_contexts and r["n_contexts_rejected"] > num_contexts)

    return responses

def get_dataset_with_context(audio_keys: set[str], num_contexts = 2, split="train"):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined",
        split=split,
        token=True,
        num_proc=4
    )

    def filter_response(x):
        return x["audio_a_key"][0] in audio_keys and x["audio_b_key"][0] in audio_keys
    responses = responses.filter(filter_response)

    responses_df = responses.to_polars()
    def fill_audios(df, chosen):
        return df.with_columns(
            chosen_audio_key = pl.col("audio_a_key") if chosen == "a" else pl.col("audio_b_key"),
            rejected_audio_key = pl.col("audio_b_key") if chosen == "a" else pl.col("audio_a_key")
        )
    responses_df = responses_df.partition_by("chosen", as_dict=True)
    responses_df = pl.concat([fill_audios(responses_df[("a",)], "a"), fill_audios(responses_df[("b", )], "b")])

    responses_df = responses_df.partition_by("annotator")

    def process_annotator(df):
        chosen_audios = df["chosen_audio_key"].to_list()
        rejected_audios = df["rejected_audio_key"].to_list()

        return df.with_columns(
            context_chosen_audio_keys = pl.lit(chosen_audios),
            n_contexts_chosen = len(chosen_audios),
            context_rejected_audio_keys = pl.lit(rejected_audios),
            n_contexts_rejected = len(rejected_audios)
        )

    responses_df = [process_annotator(a) for a in responses_df]

    responses = Dataset.from_polars(pl.concat(responses_df))
    responses = responses.filter(lambda r: r["n_contexts_chosen"] >= num_contexts and r["n_contexts_rejected"] >= num_contexts)

    return responses

def get_responses_for_visualization_dataset(audio_keys: set[str], num_annotators = 9):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined",
        split="train",
        token=True,
        num_proc=4
    )

    def filter_response(x):
        return x["audio_a_key"][0] in audio_keys and x["audio_b_key"][0] in audio_keys
    responses = responses.filter(filter_response)

    pairs = load_dataset(
            "datapointai/text-to-speech-human-preferences-315k",
            "pairs",
            split="train",
            token=True,
            num_proc=4,
            columns=["pair_key", "category"]
        )
    pairs_df = pairs.to_polars()
    pairs_df = pairs_df.partition_by("pair_key", as_dict=True)

    def fill_category(sample):
        pair = pairs_df[(sample["pair_key"],)]
        print("pair", pair)
        return sample | {
            "category": pair["category"]
        }

    responses = responses.map(fill_category)

    del pairs
    del pairs_df

    responses_df = responses.to_polars()
    def fill_audios(df, chosen):
        return df.with_columns(
            chosen_audio_key = pl.col("audio_a_key") if chosen == "a" else pl.col("audio_b_key"),
            rejected_audio_key = pl.col("audio_b_key") if chosen == "a" else pl.col("audio_a_key")
        )

    # responses_df = responses_df.partition_by("annotator")
    # responses_df = random.sample(responses_df, num_annotators)
    # responses_df = pl.concat(responses_df)

    responses_df = responses_df.partition_by("chosen", as_dict=True)
    responses_df = pl.concat([fill_audios(responses_df[("a",)], "a"), fill_audios(responses_df[("b", )], "b")])

    return Dataset.from_polars(responses_df)
