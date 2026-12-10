import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
MOBLEY = (
    "https://raw.githubusercontent.com/MobleyLab/benchmarksets/"
    "5233e0a1529b3c3ba9adf8c245de2b658e5fbf40/input_files/cb7-set2/prmtop-rst7"
)
BOLHUIS = (
    "https://raw.githubusercontent.com/choderalab/openmmtools/"
    "f6fe77ad09a1122ffe87e29e5b76a4c2761b5be2/openmmtools/data/cb7-b2"
)
INPUTS = {
    f"cb7-{guest}": (f"{MOBLEY}/cb7-{guest}.prmtop", f"{MOBLEY}/cb7-{guest}.rst7")
    for guest in (2, 8, 20)
}
INPUTS["cb7-b2"] = (f"{BOLHUIS}/complex-explicit.prmtop", f"{BOLHUIS}/complex-explicit.inpcrd")


def main():
    manifest = {}
    for system, urls in INPUTS.items():
        destination = ROOT / "inputs" / system
        destination.mkdir(parents=True, exist_ok=True)
        for filename, url in zip(("complex.prmtop", "complex.rst7"), urls, strict=True):
            with urlopen(url, timeout=60) as response:
                data = response.read()
            path = destination / filename
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Refusing to overwrite different input: {path}")
            path.write_bytes(data)
            manifest[path.relative_to(ROOT).as_posix()] = {
                "source": url,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        print(f"Fetched {system}", flush=True)
    (ROOT / "inputs" / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
