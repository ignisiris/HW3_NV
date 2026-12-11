import torch.nn.functional as F
from torch import nn


class HiFiGANLoss(nn.Module):
    def __init__(self, feature_weight=2.0, mel_weight=45.0):
        super().__init__()
        self.feature_weight = feature_weight
        self.mel_weight = mel_weight

    def discriminator_loss(self, real_outputs, fake_outputs):
        loss = 0
        for (real_score, _), (fake_score, _) in zip(
            real_outputs, fake_outputs, strict=True
        ):
            loss = loss + (real_score - 1).square().mean() + fake_score.square().mean()
        return loss

    def generator_loss(self, real_outputs, fake_outputs, real_mel, fake_mel):
        loss_adv = 0
        loss_fm = 0
        for (_, real_features), (score, fake_features) in zip(
            real_outputs, fake_outputs, strict=True
        ):
            loss_adv = loss_adv + (score - 1).square().mean()
            for real, fake in zip(real_features, fake_features, strict=True):
                loss_fm = loss_fm + F.l1_loss(fake, real.detach())
        loss_mel = F.l1_loss(fake_mel, real_mel)
        loss_gen = loss_adv + self.feature_weight * loss_fm + self.mel_weight * loss_mel
        return {
            "loss_gen": loss_gen,
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
        }
