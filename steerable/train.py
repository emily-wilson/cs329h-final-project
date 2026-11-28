from pathlib import Path

from datasets import load_dataset
from transformers import TrainingArguments, Wav2Vec2FeatureExtractor
from steerable.steerable_utils import SteerablePluralismModel, SteerablePluralismTrainer
from utils.data_utils import DataCollator, MAX_LENGTH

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

@app.function(
        gpu="t4",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
    ) 
def run_training():
    wandb.init()
    
    print("constructing feature extractor")
    feature_extractor = Wav2Vec2FeatureExtractor(sampling_rate=16_000, padding_value=-1)

    print("loading dataset")
    dataset = load_dataset(
        "emilymcf/tts-human-preferences-joined-with-audios",
        split="train",
        token=True,
        num_proc=24
    )
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print("building dataset partition")
    df_by_annotator = train_dataset.to_polars()
    print("partitioning")
    df_by_annotator = df_by_annotator.partition_by("annotator", as_dict=True)

    steerable_model = SteerablePluralismModel(
        feature_extractor=feature_extractor,
        max_length=MAX_LENGTH,
        sample_rate=16_000,
        hidden_dim=100
    )

    args = TrainingArguments(
        # other args and kwargs here
        report_to="wandb",  # enable logging to W&B
        run_name="initial run",  # name of the W&B run (optional)
        logging_steps=1,  # how often to log to W&B
        remove_unused_columns=False,
        num_train_epochs=2
    )

    trainer = SteerablePluralismTrainer(
        model=steerable_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(
            max_length=5000,
            df_by_annotator=df_by_annotator
        )
    )

    print("training :)")
    trainer.train()

if __name__ == "__main__":
    run_training()