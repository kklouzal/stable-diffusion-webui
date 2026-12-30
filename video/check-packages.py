"""Fail when a package of the video engine needs another one that is missing here or has the wrong version."""
import importlib.metadata as metadata
import sys

from packaging.requirements import Requirement

problems = []
for package in metadata.distributions(path=[sys.argv[1]]):
    for text in package.requires or []:
        need = Requirement(text)
        if need.marker and not need.marker.evaluate({"extra": ""}):
            continue
        try:
            version = metadata.version(need.name)
        except metadata.PackageNotFoundError:
            version = None
        if version is None or not need.specifier.contains(version, prereleases=True):
            problems.append(f"{package.metadata['Name']} needs {need.name}{need.specifier}, here is {version or 'none'}")
if problems:
    sys.exit("\n".join(problems))
