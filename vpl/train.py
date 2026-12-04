from pathlib import Path
import modal
from transformers import TrainingArguments
from datasets import load_dataset
from utils.data_utils import get_dataset_with_per_category_context, DataCollator, MAX_LENGTH, extract_audio_features, get_dataset_with_context
import wandb
from vpl.reward_model_utils import RewardModel, RewardTrainer, compute_loss
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from transformers.trainer_callback import ProgressCallback


ROOT = Path(__file__).resolve().parent.parent

## Most of this comes from the modal setup instructions: https://modal.com/docs/guide
app = modal.App("vpl")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(ROOT / "vpl", remote_path="/root/vpl")
    .add_local_dir(ROOT / "utils", remote_path="/root/utils")
)

HIDDEN_DIM = 256
LATENT_DIM=256
NUM_CONTEXTS = 3

RUN_TEST = False

## This will train the reward function following the VPL algorithm
@app.function(
        gpu="a10",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=6*60*60, # 6 hrs
        ephemeral_disk=1000 * 1024,
        memory=32768
    )
def train_reward_model():
    ## Training code comes largely from HuggingFace docs (https://huggingface.co/docs/transformers/en/tasks/text-to-speech)
    run_config = {
        "hidden_dim": str(HIDDEN_DIM),
        "latent_dim": str(LATENT_DIM),
        "num_contexts": str(NUM_CONTEXTS),
        "mode": "aggregated"
    }
    run = wandb.init(project="CS329H-vpl", config=run_config)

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

    feature_extractor = pipeline(
        task=Tasks.emotion_recognition,
        model="iic/emotion2vec_plus_large",
        disable_pbar=True 
    )
    
    audio = audio.map(extract_audio_features, remove_columns=["audio"], batched=True, batch_size=16, fn_kwargs={"feature_extractor": feature_extractor})
    
    audio_df = audio.to_polars()
    audio_df = audio_df.partition_by("audio_key", as_dict=True)

    audio_keys = set([a["audio_key"] for a in audio if a["duration_seconds"] <= MAX_LENGTH])

    
    print("getting dataset with context")
    dataset = get_dataset_with_context(audio_keys, NUM_CONTEXTS)
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print("loading encoders")

    reward_model = RewardModel(
        encoder_embed_dim=1024,
        decoder_embed_dim=1024,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
    )

    args = TrainingArguments(
        # other args and kwargs here
        report_to="wandb",  # enable logging to W&B
        run_name="initial run",  # name of the W&B run (optional)
        logging_steps=100,  # how often to log to W&B
        remove_unused_columns=False,
        num_train_epochs=50,
        eval_strategy="epoch",    
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4
    )

    trainer = RewardTrainer(
        model=reward_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(
            audios_df=audio_df,
            num_contexts=NUM_CONTEXTS,
        ),
        compute_metrics=compute_loss
    )

    # removes all of the metric logging to the console
    trainer.remove_callback(ProgressCallback)

    print("running training")

    trainer.train()

    reward_model.save_pretrained(f"num_contexts_{NUM_CONTEXTS}")
    reward_model.push_to_hub("emilymcf/vpl-reward-model", private=True)

    if RUN_TEST:
        test_audio = load_dataset(
            "datapointai/text-to-speech-human-preferences-315k",
            "audio",
            split="test",
            token=True,
            columns=["audio_key", "audio", "sample_rate", "duration_seconds"],
            num_proc=4
        )
    
        test_audio = test_audio.map(extract_audio_features, remove_columns=["audio"], batched=True, batch_size=16, fn_kwargs={"feature_extractor": feature_extractor})
            
        test_audio_df = test_audio.to_polars()
        test_audio_df = test_audio_df.partition_by("audio_key", as_dict=True)
    
        test_audio_keys = set(list(test_audio["audio_key"]))

        test_dataset = get_dataset_with_per_category_context(test_audio_keys, NUM_CONTEXTS, split="test")

        trainer.data_collator = DataCollator(
            audios_df=test_audio_df,
            num_contexts=NUM_CONTEXTS
        )

        predictions = trainer.predict(test_dataset)
        metrics = compute_loss(predictions)
        
        run.log({
            "test_accuracy": metrics["accuracy"],
            "test_loss": metrics["loss_val"]
        })

    