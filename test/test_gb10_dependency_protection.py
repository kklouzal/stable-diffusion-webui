import json
import os
import re
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from test.helpers import ROOT, load_source


def _prepare_resolver_input(tmp_path: Path, requirements: str):
    source = tmp_path / "requirements.txt"
    source.write_text(requirements, encoding="utf-8")
    protected = tmp_path / "protected.txt"
    protected.write_text("setuptools==80.9.0\nnumpy==2.5.2\ntorch==2.14.0a0+4fdf77b\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "docker" / "prepare-resolver-input.py"),
            "--source",
            str(source),
            "--target",
            str(tmp_path / "resolver.txt"),
            "--wheel-dir",
            str(tmp_path / "wheels"),
            "--protected-constraints-file",
            str(protected),
        ],
        capture_output=True,
        text=True,
    )
    return result, tmp_path / "resolver.txt"


def test_prepare_resolver_excludes_all_nvidia_base_packages(tmp_path: Path):
    result, target = _prepare_resolver_input(tmp_path, "setuptools>=70  # build backends\nnumpy\nrequests\ntorch==2.14.0a0+4fdf77b\nnvidia-cudnn-cu13\n")

    assert result.returncode == 0, result.stderr
    assert target.read_text(encoding="utf-8") == "requests\n"
    assert "removed protected resolver inputs: numpy, nvidia-cudnn-cu13, setuptools, torch\n" in result.stdout


@pytest.mark.parametrize("requirement", [
    "setuptools==69.5.1",  # the dead pin requirements_versions.txt carried
    "numpy<2",
    "torchaudio>=2",  # protected but absent from the base
    "torch @ https://example.invalid/torch.whl",
])
def test_prepare_resolver_rejects_a_protected_requirement_the_base_version_does_not_satisfy(tmp_path: Path, requirement):
    result, target = _prepare_resolver_input(tmp_path, f"requests\n{requirement}\n")

    assert result.returncode != 0
    assert requirement in result.stderr
    assert not target.exists()


def test_app_requirements_pin_no_protected_package():
    names = {"setuptools", "numpy", "pillow", "torch", "torchvision", "triton"}
    for line in (ROOT / "requirements_versions.txt").read_text(encoding="utf-8").splitlines():
        name = re.split(r"[<>=!~ ;\[]", line.strip(), maxsplit=1)[0].lower()
        if name in names:
            assert not re.search(r"[<>=!~]", line), line


def test_protected_resolver_stubs_preserve_versions_without_base_dependencies(tmp_path: Path):
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("numpy==2.5.2\npip==26.2.1\n", encoding="utf-8")
    wheels = tmp_path / "wheels"
    requirements = tmp_path / "stubs.txt"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "docker" / "create-protected-package-stubs.py"),
            "--constraints",
            str(constraints),
            "--wheel-dir",
            str(wheels),
            "--requirements-out",
            str(requirements),
        ],
        check=True,
    )

    built = list(wheels.glob("*.whl"))
    assert [wheel.name for wheel in built] == ["numpy-2.5.2-py3-none-any.whl"]
    assert requirements.read_text().strip() == str(built[0].resolve())
    with zipfile.ZipFile(built[0]) as archive:
        metadata = archive.read("numpy-2.5.2.dist-info/METADATA").decode()
    assert "Name: numpy\n" in metadata
    assert "Version: 2.5.2\n" in metadata
    assert "Requires-Dist:" not in metadata


def test_stack_checker_treats_every_named_base_package_as_protected():
    checker = load_source("check_protected_stack", "docker/check-protected-stack.py")

    assert checker.is_protected("numpy", {"numpy"})
    data = {
        "exact": {name: {"present": True} for name in checker.REQUIRED_PRESENT},
        "base_protected_names": ["numpy"],
        "packages": {},
    }
    assert checker.validate_baseline(data) == ["NVIDIA base package is absent: numpy"]


def make_dist(site: Path, name: str, version: str, requires=(), installer="pip", direct_url=None) -> Path:
    dist_info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir(parents=True)
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {req}\n" for req in requires)
    (dist_info / "METADATA").write_text(metadata, encoding="utf-8")
    (dist_info / "INSTALLER").write_text(f"{installer}\n", encoding="utf-8")
    if direct_url:
        (dist_info / "direct_url.json").write_text(json.dumps({"url": direct_url, "dir_info": {}}), encoding="utf-8")
    return dist_info


def test_stack_checker_snapshots_effective_protected_distribution(tmp_path: Path, monkeypatch):
    checker = load_source("check_protected_stack_effective", "docker/check-protected-stack.py")
    effective = checker.md.PathDistribution(make_dist(tmp_path / "site", "setuptools", "81.0.0"))
    shadowed = checker.md.PathDistribution(make_dist(tmp_path / "shadowed", "setuptools", "68.1.2"))
    monkeypatch.setattr(checker.md, "distributions", lambda: iter((effective, shadowed)))

    result = checker.snapshot({"setuptools"}, tmp_path / "protected.txt")

    assert result["packages"]["setuptools"]["version"] == "81.0.0"


def run_with_site(site: Path, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site)
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True)


def test_protected_resolver_stubs_declare_only_released_requirements(tmp_path: Path):
    site = tmp_path / "site"
    make_dist(site, "gb10-parent", "1.0", [
        "gb10-released>=2.0,<3",
        "gb10-protected>=1",
        "gb10-released[extra]<2.5",
        "gb10-other; extra == 'test'",
        "gb10-released<9; sys_platform == 'win32'",
    ])
    make_dist(site, "gb10-leaf", "1.0")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("gb10-parent==1.0\ngb10-leaf==1.0\n", encoding="utf-8")
    floors = tmp_path / "floors.txt"
    floors.write_text("gb10-released>=2.1\ngb10-other>=1\n", encoding="utf-8")
    dependents = tmp_path / "dependents.txt"

    result = run_with_site(
        site,
        str(ROOT / "docker" / "create-protected-package-stubs.py"),
        "--constraints", str(constraints),
        "--wheel-dir", str(tmp_path / "wheels"),
        "--requirements-out", str(tmp_path / "stubs.txt"),
        "--released-floors", str(floors),
        "--dependents-out", str(dependents),
    )
    assert result.returncode == 0, result.stderr

    assert dependents.read_text(encoding="utf-8") == "gb10-parent==1.0\n"
    with zipfile.ZipFile(tmp_path / "wheels" / "gb10_parent-1.0-py3-none-any.whl") as archive:
        metadata = archive.read("gb10_parent-1.0.dist-info/METADATA").decode()
    requires = [line for line in metadata.splitlines() if line.startswith("Requires-Dist:")]
    assert requires == ["Requires-Dist: gb10-released<2.5", "Requires-Dist: gb10-released<3,>=2.0"]
    with zipfile.ZipFile(tmp_path / "wheels" / "gb10_leaf-1.0-py3-none-any.whl") as archive:
        assert "Requires-Dist:" not in archive.read("gb10_leaf-1.0.dist-info/METADATA").decode()


def test_protected_resolver_stubs_reject_pin_that_does_not_match_install(tmp_path: Path):
    site = tmp_path / "site"
    make_dist(site, "gb10-parent", "1.1")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("gb10-parent==1.0\n", encoding="utf-8")
    floors = tmp_path / "floors.txt"
    floors.write_text("gb10-released>=2\n", encoding="utf-8")

    result = run_with_site(
        site,
        str(ROOT / "docker" / "create-protected-package-stubs.py"),
        "--constraints", str(constraints),
        "--wheel-dir", str(tmp_path / "wheels"),
        "--requirements-out", str(tmp_path / "stubs.txt"),
        "--released-floors", str(floors),
        "--dependents-out", str(tmp_path / "dependents.txt"),
    )
    assert result.returncode != 0
    assert "does not match installed 1.1" in result.stderr


def snapshot_site(tmp_path: Path) -> Path:
    site = tmp_path / "site"
    make_dist(site, "torch", "2.99.0", ["gb10-stack-dep>=1"])
    make_dist(site, "gb10-stack-dep", "1.0")
    make_dist(site, "gb10-stock", "1.5")
    make_dist(site, "gb10-local-build", "1.0+nv1")
    make_dist(site, "gb10-source-build", "1.0", direct_url="file:///opt/src/gb10-source-build")
    make_dist(site, "gb10-dpkg", "1.0", installer="debian")
    make_dist(site, "nvidia-gb10-lib", "1.0")
    return site


def test_base_snapshot_releases_stock_wheels_with_ngc_floor(tmp_path: Path):
    site = snapshot_site(tmp_path)
    released = tmp_path / "released.txt"
    released.write_text("# comment\ngb10_stock  # trailing comment\n", encoding="utf-8")
    out = tmp_path / "out"

    result = run_with_site(site, str(ROOT / "docker" / "snapshot-base-packages.py"), "--released", str(released), "--out-dir", str(out))
    assert result.returncode == 0, result.stderr

    assert (out / "base-python-released-floors.txt").read_text(encoding="utf-8") == "gb10-stock>=1.5\n"
    names = set((out / "base-python-protected-names.txt").read_text(encoding="utf-8").split())
    assert {"torch", "gb10-stack-dep", "gb10-local-build", "gb10-dpkg"} <= names
    assert "gb10-stock" not in names
    constraints = (out / "base-python-protected-constraints.txt").read_text(encoding="utf-8").splitlines()
    assert "torch==2.99.0" in constraints
    assert not any(line.startswith("gb10-stock==") for line in constraints)


def test_base_snapshot_rejects_packages_that_break_the_release_rule(tmp_path: Path):
    site = snapshot_site(tmp_path)
    released = tmp_path / "released.txt"
    released.write_text(
        "gb10-stack-dep\ngb10-local-build\ngb10-source-build\ngb10-dpkg\nnvidia-gb10-lib\ngb10-missing\n",
        encoding="utf-8",
    )

    result = run_with_site(site, str(ROOT / "docker" / "snapshot-base-packages.py"), "--released", str(released), "--out-dir", str(tmp_path / "out"))
    assert result.returncode != 0
    for expected in (
        "gb10-stack-dep: in the requirement closure of torch",
        "gb10-local-build: not a stock PyPI wheel (local version label 1.0+nv1)",
        "gb10-source-build: not a stock PyPI wheel (installed from file:///opt/src/gb10-source-build)",
        "gb10-dpkg: not a stock PyPI wheel (installed by debian, not a pip wheel)",
        "nvidia-gb10-lib: CUDA/NVIDIA package prefixes are never released",
        "gb10-missing: released but not installed in the base image",
    ):
        assert expected in result.stderr
    assert not (tmp_path / "out").exists()


def test_base_snapshot_rejects_inherited_packages_changed_before_protection(tmp_path: Path):
    site = snapshot_site(tmp_path)
    make_dist(site, "mslk", "1.0+nv1")
    released = tmp_path / "released.txt"
    released.write_text("gb10-stock\n", encoding="utf-8")
    pristine = tmp_path / "pristine.txt"
    pristine.write_text("torch==2.99.0\ngb10-stack-dep==0.9\ngb10-gone==1.0\nmslk==0.1\n", encoding="utf-8")
    args = [str(ROOT / "docker" / "snapshot-base-packages.py"), "--released", str(released), "--out-dir", str(tmp_path / "out")]

    result = run_with_site(site, *args, "--pristine", str(pristine))
    assert result.returncode != 0
    assert "gb10-stack-dep: NGC ships 0.9 but a build step changed it to 1.0" in result.stderr
    assert "gb10-gone: NGC ships 1.0 but a build step removed it" in result.stderr
    assert "mslk: NGC ships 0.1 but a build step changed it to 1.0+nv1" in result.stderr
    assert not (tmp_path / "out").exists()

    pristine.write_text("torch==2.99.0\ngb10-stack-dep==1.0\nmslk==1.0+nv1\n", encoding="utf-8")
    result = run_with_site(site, *args, "--pristine", str(pristine))
    assert result.returncode == 0, result.stderr
    assert "mslk==1.0+nv1" in (tmp_path / "out" / "base-python-protected-constraints.txt").read_text().splitlines()


def test_stack_checker_validates_released_floors_and_declared_requirements(tmp_path: Path, monkeypatch):
    import importlib.metadata as md

    checker = load_source("check_protected_stack_released", "docker/check-protected-stack.py")
    site = tmp_path / "site"
    dists = [
        md.PathDistribution(make_dist(site, "gb10-released", "2.5")),
        md.PathDistribution(make_dist(site, "gb10-floored", "0.9")),
        md.PathDistribution(make_dist(site, "gb10-capper", "1.0", ["gb10-released<2.4", "gb10-released>=9; extra == 'x'"])),
        md.PathDistribution(make_dist(site, "gb10-happy", "1.0", ["gb10-released>=2", "gb10-unreleased<0"])),
        md.PathDistribution(make_dist(site / "shadowed", "gb10-released", "1.0")),
    ]
    monkeypatch.setattr(checker.md, "distributions", lambda: iter(dists))
    floors = tmp_path / "floors.txt"
    floors.write_text("gb10-released>=2.0\ngb10-floored>=1.0\ngb10-absent>=1\n", encoding="utf-8")

    report, problems = checker.check_released(checker.load_released_floors(floors))

    assert report["gb10-released"] == {"floor": "2.0", "installed": "2.5"}
    assert sorted(problems) == [
        "gb10-capper requires gb10-released<2.4, installed 2.5",
        "released package below NGC floor: gb10-floored 0.9 < 1.0",
        "released package is absent: gb10-absent",
    ]


def run_assert_resolved(tmp_path: Path, install: list[dict], *args: str) -> subprocess.CompletedProcess:
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"install": install}), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(ROOT / "docker" / "assert-resolved-package.py"), "--report", str(report), *args],
        capture_output=True,
        text=True,
    )


def test_assert_resolved_package_floors_wheels_and_absence(tmp_path: Path):
    install = [
        {"metadata": {"name": "Tokenizers", "version": "0.22.2"}, "download_info": {"url": "https://x/tokenizers-0.22.2-cp39-abi3-any.whl"}},
        {"metadata": {"name": "depth_anything", "version": "2024.1.22.0"}, "download_info": {"url": "file:///o/depth_anything-2024.1.22.0.tar.gz"}},
        {"metadata": {"name": "transformers", "version": "5.7.0rc1"}, "download_info": {"url": "https://x/transformers-5.7.0rc1-py3-none-any.whl"}},
    ]

    ok = run_assert_resolved(tmp_path, install, "--package", "tokenizers", "--min-version", "0.22.2", "--require-wheel")
    assert ok.returncode == 0, ok.stderr
    assert "tokenizers: resolved 0.22.2" in ok.stdout
    # Names match canonically (case and '-'/'_'/'.').
    assert run_assert_resolved(tmp_path, install, "--package", "Depth-Anything", "--min-version", "2024.1.22.0").returncode == 0
    assert "not a wheel" in run_assert_resolved(tmp_path, install, "--package", "depth_anything", "--require-wheel").stderr
    # A pre-release of the floor version is below the floor.
    assert "below required floor" in run_assert_resolved(tmp_path, install, "--package", "transformers", "--min-version", "5.7.0").stderr
    # Missing from the report fails unless absence is what is asserted.
    missing = run_assert_resolved(tmp_path, install, "--package", "controlnet_aux", "--min-version", "0.0.9")
    assert missing.returncode != 0 and "expected one pip report entry, found 0" in missing.stderr
    assert run_assert_resolved(tmp_path, install, "--package", "opencv-python", "--absent").returncode == 0
    assert "unexpectedly present" in run_assert_resolved(tmp_path, install, "--package", "tokenizers", "--absent").stderr


def test_stack_checker_snapshot_is_its_own_output_path(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "docker" / "check-protected-stack.py"), "--snapshot", str(tmp_path / "a.json"), "--out", str(tmp_path / "b.json")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "--snapshot writes a baseline" in result.stderr
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def make_wheel(directory: Path, name: str, version: str, requires: list[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / f"{name}-{version}-py2.py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n" + "".join(f"Requires-Dist: {req}\n" for req in requires)
    metadata += "Description-Content-Type: text/markdown\n\nbody\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{name}/dpt.py", "x = 1\n")
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{dist_info}/RECORD", "")
    return wheel


def test_headless_opencv_wheel_override_rewrites_only_the_opencv_requirement(tmp_path: Path):
    patcher = load_source("patch_headless_opencv_wheels", "docker/patch-headless-opencv-wheels.py")
    source = make_wheel(tmp_path / "src", "depth_anything_v2", "2024.7.1.0", ["opencv-python", "torch", "torchvision"])
    target = tmp_path / patcher.patched_wheel_name(source)
    assert target.name == "depth_anything_v2-2024.7.1.0-1gb10opencvheadless-py2.py3-none-any.whl"

    patcher.patch_wheel(source, target)

    with zipfile.ZipFile(target) as archive:
        metadata = archive.read("depth_anything_v2-2024.7.1.0.dist-info/METADATA").decode()
        record = archive.read("depth_anything_v2-2024.7.1.0.dist-info/RECORD").decode()
        module = archive.read("depth_anything_v2/dpt.py")
    assert "Requires-Dist: opencv-python-headless\nRequires-Dist: torch\nRequires-Dist: torchvision\n" in metadata
    assert "Requires-Dist: opencv-python\n" not in metadata
    assert metadata.endswith("Description-Content-Type: text/markdown\n\nbody\n")
    assert f"depth_anything_v2/dpt.py,{patcher.record_hash(module)},{len(module)}" in record

    # A wheel without exactly one opencv-python requirement fails the build instead of passing unpatched.
    plain = make_wheel(tmp_path / "plain", "facexlib", "0.3.0", ["numpy"])
    with pytest.raises(SystemExit, match="matches: 0"):
        patcher.patch_wheel(plain, tmp_path / "plain-out.whl")


def test_headless_opencv_override_matches_requirement_names_exactly():
    patcher = load_source("patch_headless_opencv_wheels_names", "docker/patch-headless-opencv-wheels.py")

    assert patcher.requirement_name("depth_anything @ https://x/depth_anything-2024.1.22.0-py2.py3-none-any.whl#sha256=00") == "depth-anything"
    assert patcher.requirement_name("depth_anything_v2 @ https://x/y.whl") == "depth-anything-v2"
    assert patcher.requirement_name("facexlib>=0.3") == "facexlib"
    assert patcher.requirement_name("# depth_anything") is None
    assert set(patcher.PACKAGES) == {"facexlib", "depth-anything", "depth-anything-v2"}
