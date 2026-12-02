from pathlib import Path

from datasets import load_dataset, Audio
from utils.data_utils import MAX_LENGTH, get_responses_for_visualization_dataset, process_data_for_visualization, extract_audio_features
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
        gpu="a10",
        image=image,
        secrets=[modal.Secret.from_name("huggingface-secret")],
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
    audio = audio.filter(lambda a: a["duration_seconds"] <= MAX_LENGTH, input_columns=["duration_seconds"])

    audio_keys = set(audio["audio_key"])
    
    # print("loading dataset")
    dataset = get_responses_for_visualization_dataset(audio_keys)
    # print(dataset)

    audio = audio.map(extract_audio_features, batched=True, batch_size=16, remove_columns=["audio"], fn_kwargs={"feature_extractor": feature_extractor})
    print(audio)

    audio_df = audio.to_polars()
    audio_df = audio_df.partition_by("audio_key", as_dict=True)

    dataset = dataset.map(process_data_for_visualization, batched=True, batch_size=8, fn_kwargs={"audio_df": audio_df})
    print(dataset)

    dataset.push_to_hub("emilymcf/randomly-sampled-data-for-tsne")
