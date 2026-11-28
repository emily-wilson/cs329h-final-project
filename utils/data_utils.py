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
    df_by_annotator: pl.DataFrame
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    padding_value: int = -1

    def __get_contexts(self, annotator_id):
        all_responses = self.df_by_annotator.get((annotator_id,))
        print(all_responses)
    
    def __call__(self, features):
        batch = {}

        audios_chosen = []
        audios_rejected = []

        audio_a_ids = []
        audio_b_ids = []

        contexts_chosen = []
        contexts_rejected = []
        for feature in features:
            chosen_audio = feature["audio_a"] if feature["chosen"] == 'a' else feature["audio_b"]
            rejected_audio = feature["audio_a"] if feature["chosen"] == 'b' else feature["audio_b"]

            audio_a_ids.append(feature["audio_a"].get_all_samples().data.flatten())
            audio_b_ids.append(feature["audio_b"].get_all_samples().data.flatten())
            
            audios_chosen.append(chosen_audio.get_all_samples().data.flatten())
            audios_rejected.append(rejected_audio.get_all_samples().data.flatten())

            contexts = self.__get_contexts(feature["annotator"])
            # contexts_chosen.extend()
            # contexts_rejected.extend(feature["audio_contexts_rejected"])

        print(audios_chosen[0])
        input_ids = pad_sequence(
            [*audios_chosen, *audios_rejected],
            batch_first=True,
            padding_value=self.padding_value
        ).to(torch.float32)
        tensor_len = input_ids.shape[1]
        input_ids = input_ids.reshape((2, len(features), tensor_len))

        audio_input_ids = pad_sequence(
            [*audio_a_ids, *audio_b_ids],
            batch_first=True,
            padding_value=self.padding_value
        ).to(torch.float32)
        tensor_len = audio_input_ids.shape[1]
        audio_input_ids = audio_input_ids.reshape((2, len(features), tensor_len))

        num_contexts = len(contexts_chosen) // len(features)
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
        context_ids = context_ids.reshape((2, len(features), num_contexts, context_tensor_len))

        return {
            "chosen_input_ids": input_ids[0],
            "rejected_input_ids": input_ids[1],
            "audio_a_input_ids": audio_input_ids[0],
            "audio_b_input_ids": audio_input_ids[1],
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

    pairs_by_pair_key = {p["pair_key"]: p for p in pairs}

    print("loading audio dataset")
    audio = load_dataset(
        "datapointai/text-to-speech-human-preferences-315k",
        "audio",
        split=split,
        token=True,
        columns=["audio_key", "audio", "sample_rate"]
    )

    print("casting audio column")
    audio.cast_column("audio", Audio(sampling_rate=16_000))

    print("adding audio durations")
    durations = [
        librosa.get_duration(y=x["array"], sr=x["sampling_rate"]) for x in audio["audio"]
    ]
    audio = audio.add_column("duration", durations)

    print("filtering audios by duration")
    audio = audio.filter(lambda a: a["duration"] <= MAX_LENGTH)

    audio_by_audio_key = {a["audio_key"]: a["audio"] for a in audio}

    print("loading responses dataset")
    responses = load_dataset(
        "datapointai/text-to-speech-human-preferences-315k",
        "responses",
        split=split,
        token=True,
        columns=["pair_key", "prompt_id", "annotator", "chosen"]
    )

    def fill_responses(sample):
        pair = pairs_by_pair_key[sample["pair_key"]]
        if not pair:
            print("missing pair")
            return None

        audio_a_key = pair["audio_a_key"]
        audio_b_key = pair["audio_b_key"]

        if audio_a_key not in audio_by_audio_key or audio_b_key not in audio_by_audio_key:
            return None

        return {
            "prompt_id": sample["prompt_id"],
            "annotator": sample["annotator"],
            "chosen": sample["chosen"],
            "chosen_model": pair["model_a"] if sample["chosen"] == 'a' else pair["model_b"],
            "rejected_model": pair["model_b"] if sample["chosen"] == 'a' else pair["model_a"],
            "audio_a": audio_by_audio_key[audio_a_key],
            "audio_b": audio_by_audio_key[audio_b_key]
        }

    print("filling responses")
    responses = responses.map(fill_responses)

    print("pushing dataset to hub")
    responses.push_to_hub("emilymcf/tts-human-preferences-joined-with-audios")

def get_dataset_with_context(num_contexts = 2, split="train"):
    responses = load_dataset(
        "emilymcf/tts-human-preferences-joined-with-audios",
        split=split,
        token=True,
        num_proc=24
    )

    responses_by_annotator_id = {}
    responses_df = responses.to_polars()
    partition = responses_df.partition_by("annotator", as_dict=True)
    print(partition)
    for (annotator,), group_df in partition.items():
        responses_by_annotator_id[annotator] = group_df.to_dicts()
    
    # print("building response by annotator id map")
    # responses_by_annotator_id = {}
    # for response in responses:
    #     if response["annotator"] not in responses_by_annotator_id:
    #         responses_by_annotator_id[response["annotator"]] = []
    #     responses_by_annotator_id[response["annotator"]].append(response)

    def fill_context(sample):
        all_responses = responses_by_annotator_id[sample["annotator"]]
        all_responses = all_responses.filter(lambda x: x["prompt_id"] != sample["prompt_id"])

        if len(all_responses) < num_contexts:
            return None
        
        sampled_responses = random.sample(all_responses, num_contexts)

        audio_contexts_chosen = []
        audio_contexts_rejected = []

        for s in sampled_responses:
            if s["chosen"] == "a":
                audio_contexts_chosen.append(s["audio_a"])
                audio_contexts_rejected.append(s["audio_b"])
            else:
                audio_contexts_rejected.append(s["audio_a"])
                audio_contexts_chosen.append(s["audio_b"])

        return sample | {
            "audio_contexts_chosen": audio_contexts_chosen,
            "audio_contexts_rejected": audio_contexts_rejected
        }
    print("filling response context")
    responses = responses.map(fill_context, num_proc=24)

    return responses

@app.function(
        image=image,
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
)
def run_dataset():
    get_dataset_with_context()