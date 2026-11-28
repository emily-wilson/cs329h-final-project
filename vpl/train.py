from pathlib import Path
import modal
from transformers import TrainingArguments, Wav2Vec2FeatureExtractor
from datasets import load_dataset
from utils.data_utils import get_dataset_with_context, DataCollator, MAX_LENGTH


ROOT = Path(__file__).resolve().parent.parent

## Most of this comes from the modal setup instructions: https://modal.com/docs/guide
app = modal.App("vpl")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
        .add_local_dir(ROOT / "vpl", remote_path="/root/steerable")
        .add_local_dir(ROOT / "utils", remote_path="/root/utils")
)


## This will train the reward function following the VPL algorithm
@app.function(
        gpu="t4",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
    )
def train_reward_model():
    ## Training code comes largely from HuggingFace docs (https://huggingface.co/docs/transformers/en/tasks/text-to-speech)
    ## some training code implementation is also from https://github.com/WEIRDLabUW/vpl_llm. This is the implementation of the VPL paper cited in the report.
    wandb.init()
        
    feature_extractor = Wav2Vec2FeatureExtractor(sampling_rate=16_000, padding_value=-1)

    dataset = load_dataset(
        "emilymcf/tts-human-preferences-joined-with-audios",
        split=split,
        token=True,
        num_proc=24
    )
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    df_by_annotator = train_dataset.to_polars()
    df_by_annotator = df_by_annotator.partition_by("annotator", as_dict=True)

    reward_model = RewardModel

    args = TrainingArguments(
        # other args and kwargs here
        report_to="wandb",  # enable logging to W&B
        run_name="initial run",  # name of the W&B run (optional)
        logging_steps=1,  # how often to log to W&B
        remove_unused_columns=False,
        num_train_epochs=2
    )