import pyworld
import torch
import torch.nn.functional as F
import torchaudio
from nemo.collections.asr.models import ASRModel
from speechbrain.inference.classifiers import EncoderClassifier

from src.datasets.audio import load_audio


class ConformerFeatures:
    def __init__(self, checkpoint, speaker_source, device="cpu"):
        self.device = device
        self.sv = EncoderClassifier.from_hparams(
            source=speaker_source,
            savedir="saved/ecapa",
            run_opts={"device": device},
        )
        self.conformer = ASRModel.restore_from(checkpoint, map_location="cpu").to(
            device
        )
        self.conformer.freeze()
        self.conformer.preprocessor.featurizer.dither = 0

    def read(self, path, rate):
        audio, sr = load_audio(path)
        return torchaudio.functional.resample(audio, sr, rate).to(self.device)

    @torch.inference_mode()
    def reference(self, path):
        return self.sv.encode_batch(self.read(path, 16000)).squeeze(1)

    @torch.inference_mode()
    def content(self, audio, sample_rate, hop_length):
        frames = (audio.size(-1) + hop_length - 1) // hop_length
        waveform = torchaudio.functional.resample(audio, sample_rate, 16000)
        length = torch.tensor([waveform.size(-1)], device=self.device)
        mel, length = self.conformer.preprocessor(input_signal=waveform, length=length)
        content, _ = self.conformer.encoder(audio_signal=mel, length=length)

        waveform = audio[0].cpu().double().numpy()
        f0, times = pyworld.dio(waveform, sample_rate, frame_period=10.0)
        f0 = pyworld.stonemask(waveform, f0, times, sample_rate)
        f0 = torch.from_numpy(f0).float()[: 4 * frames]
        f0 = F.pad(f0, (0, 4 * frames - f0.numel()))
        pitch = torch.stack((f0.clamp_min(1).log(), f0 > 0))
        return {"content": content[..., :frames], "pitch": pitch[None].to(self.device)}
