from datasets import load_dataset, Audio, Dataset
from typing import Union, Optional
from transformers.utils import PaddingStrategy
from transformers import Wav2Vec2FeatureExtractor
import random
from dataclasses import dataclass
import torch
import json
from torch.nn.utils.rnn import pad_sequence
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

def prefix_dict_items(obj: dict, prefix: str):
    result = {}

    for key in obj.keys():
        result[f"{prefix}_{key}"] = obj[key]

    return result

@dataclass
class DataCollator:
    audios_df: pl.DataFrame
    feature_extractor: any
    padding: Union[bool, str, PaddingStrategy] = True
    pad_to_multiple_of: Optional[int] = None
    padding_value: int = 0
    num_contexts: int = 2
    use_emotion2vec: bool = True
    pad_only: bool = False

    def __get_audio_array(self, audio_key):
        audio_obj = self.audios_df[(audio_key[0],)]
        audio, _ = sf.read(io.BytesIO(audio_obj["audio"][0]["bytes"]), dtype='float32')
        audio = torch.tensor(librosa.resample(audio, orig_sr=audio_obj["sample_rate"][0], target_sr=SAMPLE_RATE))

        return audio

    def __get_contexts(self, feature):
        all_chosen_contexts = feature["context_chosen_audio_keys"]
        all_rejected_contexts = feature["context_rejected_audio_keys"]

        all_chosen_contexts = [x for x in all_chosen_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]
        all_rejected_contexts = [x for x in all_rejected_contexts if x != feature["audio_a_key"] and x != feature["audio_b_key"]]

        if len(all_chosen_contexts) < self.num_contexts or len(all_rejected_contexts) < self.num_contexts:
            return None, None
    
        chosen_contexts = random.sample(all_chosen_contexts, self.num_contexts)
        rejected_contexts = random.sample(all_rejected_contexts, self.num_contexts)

        chosen_audios = [self.__get_audio_array(key) for key in chosen_contexts]
        rejected_audios = [self.__get_audio_array(key) for key in rejected_contexts]
        
        return chosen_audios, rejected_audios

    def __extract_emotion2vec_features(self, batched_features):
        return torch.stack([torch.tensor(f["scores"][:-1]) for f in self.feature_extractor(
            batched_features,
            granularity="utterance",
            extract_embedding=True
        )])

    def __extract_features(self, batched_features):
        if self.pad_only:
            return self.feature_extractor(
                batched_features,
                sampling_rate=SAMPLE_RATE,
                pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt"
            )

        return self.feature_extractor(
            batched_features,
            sampling_rate=SAMPLE_RATE,
            pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )
    
    def __call__(self, features):
        batch = {}

        audios_chosen = []
        audios_rejected = []

        contexts_chosen = []
        contexts_rejected = []
        for feature in features:
            chosen_audio = self.__get_audio_array(feature["chosen_audio_key"])
            rejected_audio = self.__get_audio_array(feature["rejected_audio_key"])

            audios_chosen.append(chosen_audio)
            audios_rejected.append(rejected_audio)

            chosen_contexts, rejected_contexts = self.__get_contexts(feature)
            contexts_chosen.append(chosen_contexts)
            contexts_rejected.append(rejected_contexts)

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
            embeddings_chosen = self.__extract_emotion2vec_features(chosen_input_np)
            embeddings_rejected = self.__extract_emotion2vec_features(rejected_input_np)
        else:
            chosen_features = self.__extract_features(chosen_input_np)
            embeddings_chosen = chosen_features["input_values"]
            attention_mask_chosen = chosen_features["attention_mask"]

            features_rejected = self.feature_extractor(
                rejected_input_np,
                sampling_rate=SAMPLE_RATE,
                pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt"
            )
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
                    self.__extract_emotion2vec_features(context_chosen_np[i])
                )
                context_embeddings_rejected.append(
                    self.__extract_emotion2vec_features(context_rejected_np[i])
                )
            else:
                chosen_features = self.feature_extractor(
                    context_chosen_np[i],
                    sampling_rate=SAMPLE_RATE,
                    max_length=MAX_LENGTH,
                    pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                    padding=True,
                    return_tensors="pt"
                )
                features_rejected = self.feature_extractor(
                    context_rejected_np[i],
                    sampling_rate=SAMPLE_RATE,
                    max_length=MAX_LENGTH,
                    pad_to_multiple_of=int(MAX_LENGTH*SAMPLE_RATE),
                    padding=True,
                    return_tensors="pt"
                )
                context_embeddings_chosen.append(
                    chosen_features["input_values"]
                )
                context_attention_masks_chosen.append(chosen_features["attention_mask"])
                context_embeddings_rejected.append(
                    features_rejected["input_values"]
                )
                context_attention_masks_rejected.append(features_rejected["attention_mask"])
        print(f"context chosen: {context_embeddings_chosen}")
        context_embeddings_chosen = torch.stack(context_embeddings_chosen)
        context_embeddings_rejected = torch.stack(context_embeddings_rejected)

        if not self.use_emotion2vec:
            context_attention_masks_chosen = torch.stack(context_attention_masks_chosen)
            context_attention_masks_rejected = torch.stack(context_attention_masks_rejected)

        return {
            "chosen_input_ids": embeddings_chosen,
            "rejected_input_ids": embeddings_rejected,
            "context_ids_chosen": context_embeddings_chosen,
            "context_ids_rejected": context_embeddings_rejected,
            "attention_mask_chosen": attention_mask_chosen,
            "attention_mask_rejected": attention_mask_rejected,
            "contexts_attention_mask_chosen": context_attention_masks_chosen,
            "contexts_attention_mask_rejected": context_attention_masks_rejected,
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


@app.function(
        image=image,
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
)
def run_dataset():
    get_dataset_with_context()