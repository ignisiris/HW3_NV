from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir):
        root = Path(data_dir) / "transcriptions"
        self.paths = sorted(path for path in root.glob("*.txt") if path.is_file())
        if not self.paths:
            raise FileNotFoundError(f"No transcriptions in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, ind):
        path = self.paths[ind]
        text = path.read_text(encoding="utf-8-sig").strip()
        return {"utterance_id": path.stem, "text": text}
