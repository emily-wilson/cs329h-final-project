from pathlib import Path

from datasets import load_dataset, Audio
from transformers import TrainingArguments, Wav2Vec2FeatureExtractor
from steerable.steerable_utils import SteerablePluralismModel, SteerablePluralismTrainer
from utils.data_utils import DataCollator, MAX_LENGTH, get_dataset_with_context
from utils.metric_utils import compute_metrics
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

import modal
import wandb

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

## Most of this comes from the modal setup instructions: https://modal.com/docs/guide
app = modal.App("steerable-pluralism")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(ROOT / "steerable", remote_path="/root/steerable")
    .add_local_dir(ROOT / "utils", remote_path="/root/utils")
)

def get_feature_extractor(use_emotion2vec: bool = True):
    if not use_emotion2vec:
        return Wav2Vec2FeatureExtractor(sampling_rate=16_000, padding_value=-1)

    return pipeline(
        task=Tasks.emotion_recognition,
        model="iic/emotion2vec_plus_large"
    )

@app.function(
        gpu="t4",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=64768
    ) 
def run_training():
    run_config = {
        "tokenizer": "emotion2vec",
    }
    wandb.init()
    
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

    print("casting audio column")
    audio.cast_column("audio", Audio(sampling_rate=16_000))

    audio_keys = set([a["audio_key"] for a in audio if a["duration_seconds"] <= MAX_LENGTH])

    audio_df = audio.to_polars()
    audio_df = audio_df.partition_by("audio_key", as_dict=True)
    
    print("loading dataset")
    dataset = get_dataset_with_context(audio_keys)
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print("constructing models and trainer")
    steerable_model = SteerablePluralismModel(
        max_length=MAX_LENGTH,
        sample_rate=16_000,
        hidden_dim=100
    )

    args = TrainingArguments(
        # other args and kwargs here
        report_to="wandb",  # enable logging to W&B
        run_name="initial run",  # name of the W&B run (optional)
        logging_steps=5,  # how often to log to W&B
        remove_unused_columns=False,
        num_train_epochs=2,
        eval_steps=5,
        eval_strategy="steps",
        eval_on_start=True,
        do_eval=True
    )

    trainer = SteerablePluralismTrainer(
        model=steerable_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(
            audios_df=audio_df,
            feature_extractor=feature_extractor,
            use_emotion2vec=True
        ),
        compute_metrics=compute_metrics
    )

    print("training :)")
    # trainer.evaluate()
    trainer.train()

if __name__ == "__main__":
    run_training()