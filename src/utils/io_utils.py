import subprocess
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]


def download(url, output=None):
    command = [
        "curl",
        "-fsSL",
        "--retry",
        "3",
        "--connect-timeout",
        "20",
        "--proto",
        "=https,http",
        "--url",
        url,
    ]
    if output is None:
        return subprocess.check_output(command)
    subprocess.run([*command, "-o", output], check=True)
