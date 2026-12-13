import re
from textwrap import wrap

import torch

from src.text_normalization import normalize_text, split_phrases


class TextToMel:
    def __init__(self, source, savedir, device, max_chars=160, normalize=True):
        from speechbrain.inference.TTS import Tacotron2

        self.max_chars = max_chars
        self.normalize = normalize
        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": str(device)},
        )

    def phrases(self, text):
        if self.normalize:
            yield from split_phrases(normalize_text(text), self.max_chars)
        else:
            for sentence in re.split(r"(?<=[.!?;])\s+", text.strip()):
                yield from wrap(sentence, width=self.max_chars)

    def __call__(self, text):
        features = []
        for phrase in self.phrases(text):
            mel, lengths, _ = self.model.encode_text(phrase)
            features.append(mel[..., : lengths[0].item()])
        if not features:
            raise ValueError("Empty text for synthesis")
        return torch.cat(features, dim=-1)
