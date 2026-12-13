import comet_ml
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import (
    resolve_device,
    set_random_seed,
    setup_saving_and_logging,
)
from src.utils.io_utils import ROOT_PATH


@hydra.main(version_base=None, config_path="src/configs", config_name="baseline")
def main(config):
    device = torch.device(resolve_device(config.trainer.device))
    set_random_seed(config.trainer.seed)
    dataloaders = get_dataloaders(config, device)

    model = instantiate(config.model).to(device)
    discriminator = instantiate(config.discriminator).to(device)
    mel = instantiate(config.mel).to(device)
    criterion = instantiate(config.loss).to(device)

    networks = {"generator": model, "discriminator": discriminator}
    optimizers = {
        name: instantiate(
            config.optimizer, params=network.parameters(), _convert_="all"
        )
        for name, network in networks.items()
    }
    lr_schedulers = {
        name: instantiate(config.lr_scheduler, optimizer=optimizer)
        for name, optimizer in optimizers.items()
    }

    save_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name
    run_id, logger = setup_saving_and_logging(config, save_dir)
    writer = instantiate(
        config.writer,
        project_config=OmegaConf.to_container(config, resolve=True),
        run_id=run_id,
        save_dir=save_dir,
        _recursive_=False,
        _convert_="all",
    )
    try:
        trainer = Trainer(
            model=model,
            discriminator=discriminator,
            mel=mel,
            criterion=criterion,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            dataloaders=dataloaders,
            device=device,
            config=config,
            save_dir=save_dir,
            logger=logger,
            writer=writer,
        )
        trainer.train()
    finally:
        writer.close()


if __name__ == "__main__":
    main()
