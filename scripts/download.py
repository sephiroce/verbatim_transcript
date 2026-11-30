"""Download the published model files without installing inference packages."""
from hashlib import sha256
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "models"
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ZIPFORMER = (
    "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16"
    "/resolve/84fd200583460a3adb7f68b8dd6a740359a775ff"
)
FILES = {
    **{
        "zipformer/" + name: f"{ZIPFORMER}/{name}"
        for name in (
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
            "tokens.txt",
        )
    },
    "campplus.onnx": (
        f"{RELEASE}/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    ),
    "conv_tasnet_base_libri2mix.pt": (
        "https://download.pytorch.org/torchaudio/models/conv_tasnet_base_libri2mix.pt"
    ),
}
SEGMENTATION_URL = (
    f"{RELEASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
CHECKSUMS = {
    "zipformer/encoder-epoch-99-avg-1.int8.onnx": "8d0b1aa24fbedd4e3948564ab7facd151b8ce9b0c48fc987c541de2de3af5697",
    "zipformer/decoder-epoch-99-avg-1.onnx": "b29cfb4575141e50a30a22b2c4579934f3d4f45b83c9c8c08c3aef5a3fa7abfc",
    "zipformer/joiner-epoch-99-avg-1.int8.onnx": "128b80a66a1f718488af8560f9d15895109b99ff3e573f0a0130e03774ef1ced",
    "zipformer/tokens.txt": "016bdf0965029263b7ad01b742366ee542ef0bef38261510e8176ff6f2e9e668",
    "campplus.onnx": "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
    "conv_tasnet_base_libri2mix.pt": "ddf97d8341f616c6d8d1a4b20dd51042760392c6543e9eaac276c9f96eba0f0e",
    "pyannote/model.int8.onnx": "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
}


def matches(file: Path, expected: str | None) -> bool:
    if not file.is_file() or not file.stat().st_size:
        return False
    if expected is None:
        return True
    digest = sha256()
    with file.open("rb") as content:
        for block in iter(lambda: content.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def download(url: str, target: Path, expected: str | None = None) -> None:
    if matches(target, expected):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name}", flush=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        partial = Path(temporary) / target.name
        with urlopen(url, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not matches(partial, expected):
            raise ValueError(f"Invalid download: {target.name}")
        partial.replace(target)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for file, url in FILES.items():
        download(url, ROOT / file, CHECKSUMS[file])

    segmentation_path = "pyannote/model.int8.onnx"
    segmentation = ROOT / segmentation_path
    expected = CHECKSUMS[segmentation_path]
    if matches(segmentation, expected):
        print(f"Models are ready in {ROOT}")
        return
    segmentation.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=segmentation.parent) as temporary:
        archive = Path(temporary) / "segmentation.tar.bz2"
        download(SEGMENTATION_URL, archive)
        partial = Path(temporary) / segmentation.name
        with tarfile.open(archive) as bundle:
            member = next(
                item for item in bundle.getmembers()
                if item.isfile() and Path(item.name).name == segmentation.name
            )
            with bundle.extractfile(member) as model, partial.open("wb") as output:
                shutil.copyfileobj(model, output)
        if not matches(partial, expected):
            raise ValueError(f"Invalid model: {segmentation.name}")
        partial.replace(segmentation)
    print(f"Models are ready in {ROOT}")


if __name__ == "__main__":
    main()
