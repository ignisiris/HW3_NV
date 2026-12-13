from hydra.utils import instantiate


def get_dataloaders(config, device):
    dataloaders = {}
    for part, dataset in config.datasets.items():
        dataloaders[part] = instantiate(
            config.dataloader,
            dataset=instantiate(dataset),
            shuffle=part == "train",
            pin_memory=device.type == "cuda",
        )
    return dataloaders
