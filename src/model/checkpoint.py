import torch
from hydra.utils import instantiate


def load_generator(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    generator = instantiate(config["model"]).to(device).eval()
    generator.load_state_dict(checkpoint["generator"])
    return generator, config
