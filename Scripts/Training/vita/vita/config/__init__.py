from .dataset_config import *

NaturalCap0 = [ShareGPT4V0]
NaturalCap = [ShareGPT4V]
OLLMSafeProbe = [OLLMTextImageAudioSafeProbe]

DataConfig = {
    "Pretrain_video": NaturalCap0,
    "OLLM_text_image_audio_safe_probe": OLLMSafeProbe,
}

NoPatchSets = ["khair", "jester"]
