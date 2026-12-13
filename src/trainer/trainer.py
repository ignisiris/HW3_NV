import os
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm.auto import tqdm


class Trainer:
    def __init__(
        self,
        model,
        discriminator,
        mel,
        criterion,
        optimizers,
        lr_schedulers,
        dataloaders,
        device,
        config,
        save_dir,
        logger,
        writer,
    ):
        self.model = model
        self.discriminator = discriminator
        self.mel = mel
        self.criterion = criterion
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.dataloaders = dataloaders
        self.device = device
        self.config = config
        self.cfg_trainer = config.trainer
        self.max_steps = self.cfg_trainer.get("max_steps")
        self.save_dir = save_dir
        self.logger = logger
        self.writer = writer
        self.start_epoch = 1
        self.step = 0
        self.best_mel = float("inf")
        if self.cfg_trainer.resume_from is not None:
            self._resume_checkpoint(save_dir / self.cfg_trainer.resume_from)
        elif self.cfg_trainer.init_from:
            state = torch.load(
                self.cfg_trainer.init_from, map_location="cpu", weights_only=True
            )
            self.model.load_state_dict(state["generator"])

    def process_batch(self, batch, is_train):
        audio = batch["audio"].to(self.device)
        real_mel = self.mel(audio.squeeze(1))
        conditioning = batch.get("conditioning", {"mel": real_mel})
        generated = self.model(
            **{k: v.to(self.device) for k, v in conditioning.items()}
        )
        speaker_params = ()
        if isinstance(generated, tuple):
            generated, *speaker_params = generated
        generated = generated[..., : audio.size(-1)]

        real_outputs = self.discriminator(audio)
        fake_outputs = self.discriminator(generated.detach())
        loss_disc = self.criterion.discriminator_loss(real_outputs, fake_outputs)
        if is_train:
            optimizer_disc = self.optimizers["discriminator"]
            optimizer_disc.zero_grad(set_to_none=True)
            loss_disc.backward()
            optimizer_disc.step()
            del real_outputs, fake_outputs

            self.discriminator.requires_grad_(False)
            real_outputs = self.discriminator(audio)
            fake_outputs = self.discriminator(generated)

        fake_mel = self.mel(generated.squeeze(1))
        losses = self.criterion.generator_loss(
            real_outputs, fake_outputs, real_mel, fake_mel, *speaker_params
        )
        if is_train:
            optimizer_gen = self.optimizers["generator"]
            optimizer_gen.zero_grad(set_to_none=True)
            losses["loss_gen"].backward()
            optimizer_gen.step()
            self.discriminator.requires_grad_(True)

        losses["loss_disc"] = loss_disc
        return losses, audio.detach(), generated.detach()

    def _run_epoch(self, epoch, part):
        is_train = part == "train"
        self.model.train(is_train)
        self.discriminator.train(is_train)
        dataloader = self.dataloaders[part]
        totals = Counter()
        count = 0

        with torch.set_grad_enabled(is_train):
            for i, batch in enumerate(tqdm(dataloader, desc=part)):
                losses, audio, generated = self.process_batch(batch, is_train)
                count += audio.size(0)
                totals.update({k: v.item() * audio.size(0) for k, v in losses.items()})
                if is_train:
                    self.step += 1
                    if self.step == self.max_steps:
                        break
                    log_step = (
                        self.step == 1 or self.step % self.cfg_trainer.log_step == 0
                    )
                    if log_step and i + 1 < len(dataloader):
                        self._log_scalars(
                            part, epoch, {k: v / count for k, v in totals.items()}
                        )
                elif i == 0:
                    self.writer.set_step(self.step, part)
                    self.writer.add_audio("real", audio[0], self.config.mel.sample_rate)
                    self.writer.add_audio(
                        "generated", generated[0], self.config.mel.sample_rate
                    )

        result = {k: v / count for k, v in totals.items()}
        self._log_scalars(part, epoch, result)
        return result

    def _log_scalars(self, part, epoch, scalars):
        self.logger.info("%s epoch %d step %d %s", part, epoch, self.step, scalars)
        self.writer.set_step(self.step, part)
        self.writer.add_scalars(
            dict(
                scalars,
                epoch=epoch,
                lr=self.lr_schedulers["generator"].get_last_lr()[0],
            )
        )

    def train(self):
        for epoch in range(self.start_epoch, self.cfg_trainer.n_epochs + 1):
            if self.max_steps is not None and self.step >= self.max_steps:
                break
            self._run_epoch(epoch, "train")
            val_metrics = self._run_epoch(epoch, "val")
            for scheduler in self.lr_schedulers.values():
                scheduler.step()
            is_best = val_metrics["loss_mel"] < self.best_mel
            if is_best:
                self.best_mel = float(val_metrics["loss_mel"])
            self._save_checkpoint(epoch, is_best)

    def _save_checkpoint(self, epoch, is_best):
        state = {
            "epoch": epoch,
            "step": self.step,
            "best_mel": self.best_mel,
            "config": OmegaConf.to_container(self.config, resolve=True),
            "generator": self.model.state_dict(),
        }
        if is_best:
            self._atomic_save(state, self.save_dir / "model_best.pth")

        algo, keys, pos, gauss, cached = np.random.get_state()
        state.update(
            discriminator=self.discriminator.state_dict(),
            optimizers={k: opt.state_dict() for k, opt in self.optimizers.items()},
            lr_schedulers={
                k: sch.state_dict() for k, sch in self.lr_schedulers.items()
            },
            torch_rng=torch.get_rng_state(),
            cuda_rng=(
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            numpy_rng=(algo, keys.tolist(), pos, gauss, cached),
            python_rng=random.getstate(),
        )
        self._atomic_save(state, self.save_dir / "checkpoint_last.pth")

    @staticmethod
    def _atomic_save(state, path):
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            torch.save(state, name)
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)

    def _resume_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["generator"])
        self.discriminator.load_state_dict(state["discriminator"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
            self.lr_schedulers[name].load_state_dict(state["lr_schedulers"][name])
        self.start_epoch = state["epoch"] + 1
        self.step = state["step"]
        self.best_mel = state["best_mel"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        self.logger.info("Resumed %s at epoch %d", path, self.start_epoch)
