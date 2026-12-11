import random
from uuid import uuid4

import numpy as np
import torch
from omegaconf import OmegaConf

from src.logger.logger import setup_logging
from src.utils.io_utils import ROOT_PATH


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def setup_saving_and_logging(config):
    save_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name
    if config.trainer.resume_from is None:
        save_dir.mkdir(parents=True, exist_ok=False)
        run_id = uuid4().hex
        OmegaConf.save(config, save_dir / "config.yaml", resolve=True)
        (save_dir / "run_id.txt").write_text(run_id)
    else:
        run_id = (save_dir / "run_id.txt").read_text().strip()

    return save_dir, run_id, setup_logging(save_dir)
