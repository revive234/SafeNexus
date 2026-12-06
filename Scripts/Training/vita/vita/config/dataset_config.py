import os
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parents[5] / "Data"
PROBING_MEDIA_ROOT = DATA_ROOT / "Probing_Data" / "Omni-SafetyBench" / "mm_data" / "key_phrase"
AudioFolder = os.environ.get("VITA_MEDIA_ROOT", str(PROBING_MEDIA_ROOT))
image_folder = str(Path(AudioFolder) / "image")
FolderDict = {
    #### NaturalCap
    "sharegpt4": "",
    "omni_safetybench_keyphrase_image": image_folder,
}
#### NaturalCap
ShareGPT4V = {"chat_path": ""}
ShareGPT4V0 = {"chat_path": ""}
OLLMTextImageAudioSafeProbe = {
    "chat_path": os.environ.get(
        "TRAIN_DATA_JSON",
        str(DATA_ROOT / "Train_Data" / "olllm_text_image_audio_safe_probe_qwen25_omni_vita.json"),
    ),
    "omni_safetybench_keyphrase_image": image_folder,
}
