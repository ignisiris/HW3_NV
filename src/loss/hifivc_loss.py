from src.loss.hifigan_loss import HiFiGANLoss


class HiFiVCLoss(HiFiGANLoss):
    def __init__(self, feature_weight, mel_weight, speaker_weight):
        super().__init__(feature_weight, mel_weight)
        self.speaker_weight = speaker_weight

    def generator_loss(
        self, real_outputs, fake_outputs, real_mel, fake_mel, mean, log_var
    ):
        losses = super().generator_loss(real_outputs, fake_outputs, real_mel, fake_mel)
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=1).mean()
        losses["loss_spk"] = kl
        losses["loss_gen"] = losses["loss_gen"] + self.speaker_weight * kl
        return losses
