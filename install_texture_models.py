"""Install the optional local texture models. No photos are sent."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "gfpgan_1.4.onnx": ("facefusion/models-3.0.0", "728b9659bd9691bf32cbf7f61af478d94b7ba81e",
                        "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385"),
    "lama_fp32.onnx": ("Carve/LaMa-ONNX", "c3c0c9e468934d62e79c329e35d82dd09ff8c444",
                       "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"),
}


def install():
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    for name, (repo, revision, digest) in MODELS.items():
        path = folder / name
        if path.exists():
            with path.open("rb") as source:
                existing = sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    existing.update(chunk)
            if existing.hexdigest() != digest:
                raise ValueError(f"Unexpected file at {path}. Refusing to overwrite.")
            continue
        temp = path.with_suffix(".onnx.part")
        print("Downloading", name, flush=True)
        checksum = sha256()
        with urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", timeout=90) as response:
            with temp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    checksum.update(chunk)
                    out.write(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        temp.rename(path)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    install()
