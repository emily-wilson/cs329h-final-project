from datasets import load_dataset, Audio
from typing import Union, Optional
from transformers.utils import PaddingStrategy
import random
from dataclasses import dataclass
import torch
import json
from torch.nn.utils.rnn import pad_sequence
import librosa
import modal
import polars as pl

from pathlib import Path

MAX_LENGTH = 15.0
SAMPLE_RATE = 16_000
ROOT = Path(__file__).resolve().parent.parent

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
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    padding_value: int = -1
    num_contexts: int = 2

    def __get_contexts(self, feature):
        all_chosen_contexts = feature["context_chosen_audio_keys"]
        all_rejected_contexts = feature["context_rejected_audio_keys"]

        all_chosen_contexts = all_chosen_contexts.filter(lambda x: x != feature["audio_a_key"] and x != feature["audio_b_key"])
        all_rejected_contexts = all_rejected_contexts.filter(lambda x: x != feature["audio_a_key"] and x != feature["audio_b_key"])

        if len(all_chosen_contexts) < self.num_contexts or len(all_rejected_contexts) < self.num_contexts:
            return None
    
        chosen_contexts = random.sample(all_chosen_contexts, self.num_contexts)
        rejected_contexts = random.sample(all_rejected_contexts, self.num_contexts)
        
        return chosen_contexts, rejected_contexts
    
    def __call__(self, features):
        batch = {}

        audios_chosen = []
        audios_rejected = []

        contexts_chosen = []
        contexts_rejected = []
        for feature in features:
            chosen_audio = self.audios_df((["chosen_audio_key"],))
            rejected_audio = self.audios_df((feature["rejected_audio_key"],))
            
            audios_chosen.append(chosen_audio.get_all_samples().data.flatten())
            audios_rejected.append(rejected_audio.get_all_samples().data.flatten())

            chosen_contexts, rejected_contexts = self.__get_contexts(feature)
            contexts_chosen.append(chosen_contexts)
            contexts_rejected.append(rejected_contexts)

        print(audios_chosen[0])
        input_ids = pad_sequence(
            [*audios_chosen, *audios_rejected],
            batch_first=True,
            padding_value=self.padding_value
        ).to(torch.float32)
        tensor_len = input_ids.shape[1]
        input_ids = input_ids.reshape((2, len(features), tensor_len))

        print(f"chosen contexts shape: {contexts_chosen[0].shape}")
        context_ids = pad_sequence(
            [
                *contexts_chosen,
                *contexts_rejected
            ],
            batch_first=True,
            padding_value=self.padding_value
        ).to(torch.float32)
        context_tensor_len = context_ids.shape[1]
        context_ids = context_ids.reshape((2, len(features), self.num_contexts, context_tensor_len))

        return {
            "chosen_input_ids": input_ids[0],
            "rejected_input_ids": input_ids[1],
            "context_ids_chosen": context_ids[0],
            "context_ids_rejected": context_ids[1],
            ## This is pretty hacky but I think most datasets generally all use the same sampling rate
            "sr": audio[0]["sample_rate"]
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

def get_dataset_with_context(num_contexts = 2, split="train"):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined",
        split=split,
        token=True,
        num_proc=4
    )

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

    return pl.concat(responses_df)

@app.function(
        image=image,
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
)
def run_dataset():
    get_dataset_with_context()