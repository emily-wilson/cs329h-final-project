from pathlib import Path
import modal
from transformers import TrainingArguments, Wav2Vec2FeatureExtractor, AutoModelForAudioClassification, AutoProcessor
from datasets import load_dataset, Audio
from utils.data_utils import get_dataset_with_context, DataCollator, MAX_LENGTH, SAMPLE_RATE
import wandb
from vpl.reward_model_utils import RewardModel, RewardTrainer, compute_loss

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
NUM_CONTEXTS = 2


## This will train the reward function following the VPL algorithm
@app.function(
        gpu="a10",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=32768
    )
def train_reward_model():
    ## Training code comes largely from HuggingFace docs (https://huggingface.co/docs/transformers/en/tasks/text-to-speech)
    ## some training code implementation is also from https://github.com/WEIRDLabUW/vpl_llm. This is the implementation of the VPL paper cited in the report.
    run_config = {
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "num_contexts": NUM_CONTEXTS
    }
    wandb.init()
        
    feature_extractor = Wav2Vec2FeatureExtractor(
        sampling_rate=16_000,
        padding_value=0,
        return_attention_mask=True
    )

    processor = AutoProcessor.from_pretrained("facebook/wav2vec2-base-960h")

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

    print("getting dataset with context")
    dataset = get_dataset_with_context(audio_keys, NUM_CONTEXTS)
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print("loading encoders")


    audio_encoder = AutoModelForAudioClassification.from_pretrained("facebook/wav2vec2-base-960h", num_labels=768, apply_spec_augment=False)
    contexts_audio_encoder = AutoModelForAudioClassification.from_pretrained("facebook/wav2vec2-base-960h", num_labels=768, apply_spec_augment=False)

    reward_model = RewardModel(
        encoder_embed_dim=768,
        decoder_embed_dim=768,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        audio_encoder=audio_encoder,
        contexts_encoder=contexts_audio_encoder
    )

    args = TrainingArguments(
        # other args and kwargs here
        report_to="wandb",  # enable logging to W&B
        run_name="initial run",  # name of the W&B run (optional)
        logging_steps=5,  # how often to log to W&B
        remove_unused_columns=False,
        num_train_epochs=15,
        eval_strategy="epoch",    
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4
    )

    trainer = RewardTrainer(
        model=reward_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollator(
            audios_df=audio_df,
            feature_extractor=feature_extractor,
            use_emotion2vec=False,
            processor=processor,
            num_contexts=NUM_CONTEXTS
        ),
         compute_metrics=compute_loss
    )

    print("running training")

    trainer.train()