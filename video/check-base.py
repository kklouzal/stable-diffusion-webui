"""Record the CUDA and PyTorch packages of the base image, and fail when an install replaced one of them."""
import importlib.metadata as metadata
import json
import sys

PREFIXES = ("torch", "nvidia", "cupy", "triton", "numpy", "mslk", "apex", "dali")


def packages():
    names = {(d.metadata["Name"] or "").lower(): d.version for d in metadata.distributions()}
    return {name: version for name, version in names.items() if name.startswith(PREFIXES) and name != "torchsde"}


command, path = sys.argv[1:]
if command == "record":
    with open(path, "w") as f:
        json.dump(packages(), f)
else:
    with open(path) as f:
        before = json.load(f)
    after = packages()
    changed = {n: (v, after.get(n)) for n, v in before.items() if after.get(n) != v}
    if changed:
        sys.exit(f"the install replaced packages of the base image: {changed}")
    print(f"{len(before)} base packages unchanged")
