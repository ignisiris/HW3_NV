import re
from textwrap import wrap

import torch


class TextToMel:
    def __init__(self, source, savedir, device, max_chars=160):
        from speechbrain.inference.TTS import Tacotron2

        self.max_chars = max_chars
        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": str(device)},
        )

    def __call__(self, text):
        features = []
        for sentence in re.split(r"(?<=[.!?;])\s+", text.strip()):
            for phrase in wrap(sentence, width=self.max_chars):
                mel, lengths, _ = self.model.encode_text(phrase)
                features.append(mel[..., : lengths[0].item()])
        return torch.cat(features, dim=-1)
