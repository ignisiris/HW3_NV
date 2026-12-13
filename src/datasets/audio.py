import soundfile as sf
import torch
import torch.nn.functional as F


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio_tensor = torch.from_numpy(audio[:, 0]).unsqueeze(0)
    return audio_tensor, sr


def sample_segment(audio, segment_size, hop_length, is_train):
    last_frame = max(0, (audio.size(-1) - segment_size) // hop_length)
    if is_train:
        frame = torch.randint(last_frame + 1, ()).item()
    else:
        frame = last_frame // 2

    start = frame * hop_length
    segment = audio[..., start : start + segment_size]
    return F.pad(segment, (0, segment_size - segment.size(-1))), frame
