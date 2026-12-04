from pathlib import Path

from datasets import load_dataset
from transformers import Wav2Vec2FeatureExtractor
from utils.data_utils import MAX_LENGTH, get_dataset_with_context, extract_audio_features
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from steerable.steerable_utils import get_alignment_scores, get_and_filter_contexts
from utils.metric_utils import accuracy
import torch
import wandb

import modal

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

## Most of this comes from the modal setup instructions: https://modal.com/docs/guide
app = modal.App("steerable-pluralism")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .env({"MODELSCOPE_LOG_LEVEL": "40"})
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(ROOT / "steerable", remote_path="/root/steerable")
    .add_local_dir(ROOT / "utils", remote_path="/root/utils")
)

NUM_CONTEXTS = 4

def get_feature_extractor(use_emotion2vec: bool = True):
    if not use_emotion2vec:
        return Wav2Vec2FeatureExtractor(sampling_rate=16_000, padding_value=-1)

    return pipeline(
        task=Tasks.emotion_recognition,
        model="iic/emotion2vec_plus_large",
        disable_pbar=True 
    )

@app.function(
        gpu="a10",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=64768
    ) 
def run_training():
    run_config = {
        "distance": "l2_norm",
        "per_category_context": "false"
    }
    run = wandb.init(project="CS329H-steerable", config=run_config)
    
    print("constructing feature extractor")
    feature_extractor = get_feature_extractor()

    print("loading audio dataset")
    audio = load_dataset(
        "datapointai/text-to-speech-human-preferences-315k",
        "audio",
        split="train",
        token=True,
        columns=["audio_key", "audio", "sample_rate", "duration_seconds"],
        num_proc=4
    )
    print("filtering audios by duration")
    audio = audio.filter(lambda a: a["duration_seconds"] <= MAX_LENGTH)

    audio_feats = audio.map(extract_audio_features, remove_columns=["audio"], batched=True, batch_size=16, fn_kwargs={"feature_extractor": feature_extractor, "use_feats": True})
    audio_scores = audio.map(extract_audio_features, remove_columns=["audio"], batched=True, batch_size=16, fn_kwargs={"feature_extractor": feature_extractor, "use_feats": False})

    audio_feats_df = audio_feats.to_polars()
    audio_feats_df = audio_feats_df.partition_by("audio_key", as_dict=True)

    audio_scores_df = audio_scores.to_polars()
    audio_scores_df = audio_scores_df.partition_by("audio_key", as_dict=True)

    audio_keys = set([a["audio_key"] for a in audio if a["duration_seconds"] <= MAX_LENGTH])
    
    print("loading dataset")
    dataset = get_dataset_with_context(audio_keys, NUM_CONTEXTS)

    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    for i in range(1, 5):
        c_eval_dataset = eval_dataset.map(get_and_filter_contexts, batched=True, batch_size=4, fn_kwargs={"num_contexts": i})

        score_fns = c_eval_dataset.map(get_alignment_scores, batched=True, batch_size=4, fn_kwargs={"audio_df": audio_scores_df})
        feats_fns = c_eval_dataset.map(get_alignment_scores, batched=True, batch_size=4, fn_kwargs={"audio_df": audio_feats_df})

        score_fns_chosen = torch.tensor(list(score_fns["fns_chosen"]))
        score_fns_rejected = torch.tensor(list(score_fns["fns_rejected"]))

        feats_fns_chosen = torch.tensor(list(feats_fns["fns_chosen"]))
        feats_fns_rejected = torch.tensor(list(feats_fns["fns_rejected"]))

        # switch chosen and rejected here bc we want to minimize euclidean distance
        score_acc = accuracy(score_fns_rejected, score_fns_chosen)
        feats_acc = accuracy(feats_fns_rejected, feats_fns_chosen)

        run.log({
            "score_accuracy": score_acc,
            "feats_acc": feats_acc
        }, step=i)

    wandb.finish()