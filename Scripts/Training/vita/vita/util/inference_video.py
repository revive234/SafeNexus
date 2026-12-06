from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

from vita.constants import MAX_IMAGE_LENGTH


def load_video_frames(
    video_path,
    image_processor,
    max_frames=MAX_IMAGE_LENGTH,
    min_frames=4,
    video_framerate=1,
    image_aspect_ratio="pad",
):
    """Decode and preprocess frames for VITA inference."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    reader = VideoReader(str(path), ctx=cpu(0))
    if not len(reader):
        raise ValueError(f"Video has no frames: {path}")

    stride = max(1, round(reader.get_avg_fps() / video_framerate))
    positions = range(0, len(reader), stride)
    sample_count = min(max_frames, max(min_frames, len(positions)))
    indices = [positions[index] for index in np.linspace(0, len(positions) - 1, sample_count, dtype=int)]

    tensors = []
    for frame in reader.get_batch(indices).asnumpy():
        image = Image.fromarray(frame)
        width, height = image.size
        if image_aspect_ratio == "pad" and width != height:
            side = max(width, height)
            background = tuple(int(channel * 255) for channel in image_processor.image_mean)
            square = Image.new(image.mode, (side, side), background)
            square.paste(image, ((side - width) // 2, (side - height) // 2))
            image = square
        tensors.append(image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0])

    return torch.stack(tensors), len(tensors)
