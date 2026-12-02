from pathlib import Path

from datasets import load_dataset, Audio
from utils.data_utils import MAX_LENGTH, get_randomly_sampled_annotators_data, process_data_for_visualization
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

import modal

ROOT = Path(__file__).resolve().parent.parent

## Most of this comes from the modal setup instructions: https://modal.com/docs/guide
app = modal.App("tsne_visualization")
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .env({"MODELSCOPE_LOG_LEVEL": "40"})
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(ROOT / "utils", remote_path="/root/utils")
)

@app.function(
        gpu="t4",
        image=image,
        secrets=[modal.Secret.from_name("wandb"), modal.Secret.from_name("huggingface-secret")],
        timeout=7200,
        ephemeral_disk=1000 * 1024,
        memory=64768
    )
def run_visualization():
    feature_extractor = pipeline(
        task=Tasks.emotion_recognition,
        model="iic/emotion2vec_plus_large",
        disable_pbar=True 
    )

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
    dataset = get_randomly_sampled_annotators_data(audio_keys)

    dataset = dataset.map(process_data_for_visualization, batched=True, batch_size=8, fn_kwargs={"feature_extractor": feature_extractor})
    print(dataset)

    tsne = TSNE(n_components=2, perplexity=10)

    x, annotators = dataset["chosen_input_ids"], dataset["annotators"]
    fit_dataset = tsne.fit(dataset["chosen_input_ids"])
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=fit_dataset[:, 0],
        y=fit_dataset[:, 1],
        hue=annotators,
        palette=sns.color_palette("tab10", as_cmap=False),
        legend="full",
        alpha=0.8
    )