from datasets import load_dataset, Dataset
from typing import Union, Optional
from transformers.utils import PaddingStrategy
import random
from dataclasses import dataclass
import torch
import librosa
import modal
import polars as pl
import soundfile as sf
import io

from pathlib import Path

MAX_LENGTH = 15.0
SAMPLE_RATE = 16_000
ROOT = Path(__file__).resolve().parent.parent

device = "cuda:0" if torch.cuda.is_available() else "cpu"

app = modal.App("dataset-processing")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("datasets")
)

def get_audio_array(audio_key, audios_df):
    audio_obj = audios_df[(audio_key[0],)]
    audio, _ = sf.read(io.BytesIO(audio_obj["audio"][0]["bytes"]), dtype='float32')
    audio = torch.tensor(librosa.resample(audio, orig_sr=audio_obj["sample_rate"][0], target_sr=SAMPLE_RATE))

    return audio

def get_audio_features(audio_key, audios_df):
    audio_obj = audios_df[(audio_key[0],)]
    print("audio_obj", audio_obj)

    return audio_obj["audio_features"]

def get_contexts(feature, num_contexts, audios_df):
    all_chosen_contexts = feature["context_chosen_audio_keys"]
    all_rejected_contexts = feature["context_rejected_audio_keys"]

    all_chosen_contexts = [x for x in all_chosen_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]
    all_rejected_contexts = [x for x in all_rejected_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]

    if len(all_chosen_contexts) < num_contexts or len(all_rejected_contexts) < num_contexts:
        return None, None

    chosen_contexts = random.sample(all_chosen_contexts, num_contexts)
    rejected_contexts = random.sample(all_rejected_contexts, num_contexts)

    chosen_audios = [get_audio_array(key, audios_df) for key in chosen_contexts]
    rejected_audios = [get_audio_array(key, audios_df) for key in rejected_contexts]
    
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
    return torch.stack([torch.tensor(f["scores"][:-1]) for f in feature_extractor(
        batched_features,
        granularity="utterance",
        extract_embedding=True
    )])

def process_data_for_visualization(features, feature_extractor):
    audios_chosen = []
    audios_rejected = []
    annotators = []

    for feature in features:
        audios_chosen.append(get_audio_array(feature["chosen_audio_key"]))
        audios_rejected.append(get_audio_array(feature["rejected_audio_key"]))
        annotators.append(feature["annotator"])


    chosen_input_np = [a.cpu().numpy() for a in audios_chosen]
    rejected_input_np = [a.cpu().numpy() for a in audios_rejected]

    embeddings_chosen = extract_emotion2vec_features(feature_extractor, chosen_input_np)
    embeddings_rejected = extract_emotion2vec_features(feature_extractor, rejected_input_np)
    
    return {
        "chosen_input_ids": embeddings_chosen,
        "rejected_input_ids": embeddings_rejected,
        "annotator": annotators,
        "sr": SAMPLE_RATE
    }

def extract_audio_features(audio_data, feature_extractor):
  audio_samples = [a.get_all_samples().data.flatten().numpy() for a in audio_data["audio"]]
  audio_samples = [librosa.resample(a, orig_sr=audio_data["sample_rate"][0], target_sr=SAMPLE_RATE) for a in audio_samples]

  features = torch.stack([torch.tensor(f["scores"][:-1]) for f in feature_extractor(
        audio_samples,
        granularity="utterance",
        extract_embedding=True
    )])
  
  return audio_data | {
      "audio_features": features,
  }

def select_contexts(features, num_contexts):
  contexts_chosen_list = []
  contexts_rejected_list = []
  audios_chosen = []
  audios_rejected = []

  print("num features", len(features))
  contexts_chosen = features["context_chosen_audio_keys"]
  contexts_rejected = features["context_rejected_audio_keys"]
  audio_chosen_keys = features["chosen_audio_key"]
  audio_rejected_keys = features["rejected_audio_key"]

  for i in range(len(contexts_chosen)):
    chosen_contexts, rejected_contexts = get_contexts_spread(contexts_chosen[i], contexts_rejected[i], audio_chosen_keys[i], audio_rejected_keys[i], num_contexts)
    print("chosen contexts", chosen_contexts)

    if chosen_contexts is None or rejected_contexts is None:
      continue

    audios_chosen.append(audio_chosen_keys[i])
    audios_rejected.append(audio_rejected_keys[i])
    contexts_chosen_list.append(chosen_contexts)
    contexts_rejected_list.append(rejected_contexts)

  return {
    "context_chosen_audio_keys": contexts_chosen_list,
    "context_rejected_audio_keys": contexts_rejected_list,
    "chosen_audio_key": audio_chosen_keys,
    "rejected_audio_key": audio_rejected_keys,
    "sr": SAMPLE_RATE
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
        audio_features_chosen.append(get_audio_features(audio_chosen_keys[i], audio_df))
        audio_features_rejected.append(get_audio_features(audio_rejected_keys[i], audio_df))

        context_chosen_audios = [get_audio_features(key, audio_df) for key in contexts_chosen[i]]
        context_rejected_audios = [get_audio_features(key, audio_df) for key in contexts_rejected[i]]
        context_features_chosen.append(context_chosen_audios)
        context_features_rejected.append(context_rejected_audios)

    context_embeddings_chosen = torch.stack(context_features_chosen)
    context_embeddings_rejected = torch.stack(context_features_rejected)

    return {
        "chosen_input_ids": audio_features_chosen,
        "rejected_input_ids": audio_features_rejected,
        "context_ids_chosen": context_embeddings_chosen,
        "context_ids_rejected": context_embeddings_rejected,
        "sr": SAMPLE_RATE
    }

@dataclass
class DataCollator:
    audios_df: pl.DataFrame
    feature_extractor: any
    processor: any = None
    padding: Union[bool, str, PaddingStrategy] = True
    pad_to_multiple_of: Optional[int] = None
    padding_value: int = 0
    num_contexts: int = 2
    use_emotion2vec: bool = True
    pad_only: bool = False

    def __get_audio_array(self, audio_key):
        return get_audio_array(audio_key, self.audios_df)

    def __extract_features(self, batched_features):
        # if self.pad_only:
        #     padding = self.processor(
        #         batched_features,
        #         pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
        #         max_length=int(MAX_LENGTH*SAMPLE_RATE),
        #         padding=True,
        #         return_tensors="pt",
        #         return_attention_mask=True
        #     )
        #     print(f"padding: {padding}")
        #     return padding

        return self.feature_extractor(
            batched_features,
            sampling_rate=SAMPLE_RATE,
            pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )
    
    def __call__(self, features):
        audios_chosen = []
        audios_rejected = []

        contexts_chosen = []
        contexts_rejected = []
        context_lengths = [0]
        for feature in features:
            chosen_audio = self.__get_audio_array(feature["chosen_audio_key"])
            rejected_audio = self.__get_audio_array(feature["rejected_audio_key"])

            audios_chosen.append(chosen_audio)
            audios_rejected.append(rejected_audio)

            chosen_contexts, rejected_contexts = get_contexts(feature, self.num_contexts, self.audios_df)
            contexts_chosen.append(chosen_contexts)
            contexts_rejected.append(rejected_contexts)

            if chosen_contexts is not None and rejected_contexts is not None:
                context_lengths.append(len(chosen_contexts))

        audios_chosen = [audios_chosen[i] for i in range(len(audios_chosen)) if contexts_chosen[i] is not None]
        audios_rejected = [audios_rejected[i] for i in range(len(audios_rejected)) if contexts_rejected[i] is not None]
        contexts_chosen = [contexts_chosen[i] for i in range(len(contexts_chosen)) if contexts_chosen[i] is not None]
        contexts_rejected = [contexts_rejected[i] for i in range(len(contexts_rejected)) if contexts_rejected[i] is not None]

        chosen_input_np = [a.cpu().numpy() for a in audios_chosen]
        rejected_input_np = [a.cpu().numpy() for a in audios_rejected]

        embeddings_chosen = None
        embeddings_rejected = None
        attention_mask_chosen = None
        attention_mask_rejected = None
        if self.use_emotion2vec:
            embeddings_chosen = extract_emotion2vec_features(self.feature_extractor, chosen_input_np)
            embeddings_rejected = extract_emotion2vec_features(self.feature_extractor, rejected_input_np)
        else:
            chosen_features = self.__extract_features(chosen_input_np)
            embeddings_chosen = chosen_features["input_values"]
            attention_mask_chosen = chosen_features["attention_mask"]

            features_rejected = self.__extract_features(rejected_input_np)
            embeddings_rejected = features_rejected["input_values"]
            attention_mask_rejected = features_rejected["attention_mask"]

        n_contexts = len(contexts_chosen)
        context_chosen_np = [[a.cpu().numpy() for a in c] for c in contexts_chosen]
        context_rejected_np = [[a.cpu().numpy() for a in c] for c in contexts_rejected]

        context_embeddings_chosen = []
        context_embeddings_rejected = []
        context_attention_masks_chosen = []
        context_attention_masks_rejected = []
        for i in range(len(context_chosen_np)):
            if self.use_emotion2vec:
                context_embeddings_chosen.append(
                    extract_emotion2vec_features(self.feature_extractor, context_chosen_np[i])
                )
                context_embeddings_rejected.append(
                    extract_emotion2vec_features(self.feature_extractor, context_rejected_np[i])
                )
            else:
                chosen_features = self.__extract_features(context_chosen_np[i])
                features_rejected = self.__extract_features(context_rejected_np[i])
                context_embeddings_chosen.append(
                    chosen_features["input_values"]
                )
                context_attention_masks_chosen.append(chosen_features["attention_mask"])
                context_embeddings_rejected.append(
                    features_rejected["input_values"]
                )
                context_attention_masks_rejected.append(features_rejected["attention_mask"])
        context_embeddings_chosen = torch.stack(context_embeddings_chosen)
        context_embeddings_rejected = torch.stack(context_embeddings_rejected)

        if not self.use_emotion2vec:
            context_attention_masks_chosen = torch.stack(context_attention_masks_chosen)
            context_attention_masks_rejected = torch.stack(context_attention_masks_rejected)

        context_lengths = torch.cumsum(torch.tensor(context_lengths), dim=0)
        seq_start_end = torch.stack(
            [context_lengths[:-1], context_lengths[1:]], dim=1
        )
        
        return {
            "chosen_input_ids": embeddings_chosen,
            "rejected_input_ids": embeddings_rejected,
            "context_ids_chosen": context_embeddings_chosen,
            "context_ids_rejected": context_embeddings_rejected,
            "attention_mask_chosen": attention_mask_chosen,
            "attention_mask_rejected": attention_mask_rejected,
            "contexts_attention_mask_chosen": context_attention_masks_chosen,
            "contexts_attention_mask_rejected": context_attention_masks_rejected,
            "seq_start_end": seq_start_end,
            "sr": SAMPLE_RATE
        }

def build_filled_dataset(split="train"):
    print("loading pairs dataset")
    pairs = load_dataset(
        "datapointai/text-to-speech-human-preferences-315k",
        "pairs",
        split=split,
        token=True,
        columns=["pair_key", "model_a", "model_b", "audio_a_key", "audio_b_key"]
    )
    pairs_df = pairs.to_polars()
    pairs_df = pairs_df.partition_by("pair_key", as_dict=True)

    print("loading responses dataset")
    responses = load_dataset(
        "datapointai/text-to-speech-human-preferences-315k",
        "responses",
        split=split,
        token=True,
        columns=["pair_key", "prompt_id", "annotator", "chosen"]
    )

    def fill_responses(sample):
        pair = pairs_df[(sample["pair_key"],)]
        if pair is None or pair.is_empty():
            print("missing pair")
            return None

        audio_a_key = pair["audio_a_key"]
        audio_b_key = pair["audio_b_key"]
        if (audio_a_key,) not in audio_df or (audio_b_key,) not in audio_df:
            print("missing audio")
            return None

        return {
            "pair_key": sample["pair_key"],
            "prompt_id": sample["prompt_id"],
            "annotator": sample["annotator"],
            "chosen": sample["chosen"],
            "chosen_model": pair["model_a"] if sample["chosen"] == 'a' else pair["model_b"],
            "rejected_model": pair["model_b"] if sample["chosen"] == 'a' else pair["model_a"],
            "audio_a_key": audio_a_key,
            "audio_b_key": audio_b_key
        }

    print("filling responses")
    responses = responses.map(fill_responses)

    print("pushing dataset to hub")
    responses.push_to_hub("emilymcf/tts-human-preferences-joined")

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
            context_rejected_audio_keys = pl.lit(rejected_audios)
        )

    responses_df = [process_annotator(a) for a in responses_df]

    return Dataset.from_polars(pl.concat(responses_df))

def get_randomly_sampled_annotators_data(audio_keys: set[str], num_annotators = 9):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined",
        split="train",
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

    responses_df = responses_df.partition_by("annotator")
    responses_df = random.sample(responses_df, num_annotators)
    responses_df = pl.concat(responses_df)

    responses_df = responses_df.partition_by("chosen", as_dict=True)
    responses_df = pl.concat([fill_audios(responses_df[("a",)], "a"), fill_audios(responses_df[("b", )], "b")])

    return Dataset.from_polars(pl.concat(responses_df))

@app.function(
        image=image,
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
)
def run_dataset():
    get_dataset_with_context()