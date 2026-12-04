import numpy as np
import pytest
from PIL import Image

from test.helpers import TEST_FILES


@pytest.mark.usefixtures("initialize")
@pytest.mark.parametrize("restorer_name", ["gfpgan", "codeformer"])
def test_face_restorers(restorer_name, tmp_path):
    from modules import shared

    if restorer_name == "gfpgan":
        from modules import gfpgan_model
        gfpgan_model.setup_model(shared.cmd_opts.gfpgan_models_path)
        restorer = gfpgan_model.gfpgan_fix_faces
    elif restorer_name == "codeformer":
        from modules import codeformer_model
        codeformer_model.setup_model(shared.cmd_opts.codeformer_models_path)
        restorer = codeformer_model.codeformer.restore
    else:
        raise NotImplementedError("...")
    img = Image.open(TEST_FILES / "two-faces.jpg")
    np_img = np.array(img, dtype=np.uint8)
    fixed_image = restorer(np_img)
    assert fixed_image.shape == np_img.shape
    assert not np.allclose(fixed_image, np_img)  # should have visibly changed
    Image.fromarray(fixed_image).save(tmp_path / f"{restorer_name}.png")


@pytest.mark.parametrize(("module_name", "restorer_class", "custom_name", "official_name"), [
    ("gfpgan_model", "FaceRestorerGFPGAN", "My-GFPGAN-custom.pth", "GFPGANv1.4.pth"),
    ("codeformer_model", "FaceRestorerCodeFormer", "portrait-custom.pth", "codeformer-v0.1.0.pth"),
])
@pytest.mark.parametrize("source", ["local", "mixed", "download", "offline"])
def test_restoration_checkpoint_resolution(tmp_path, monkeypatch, module_name, restorer_class, custom_name, official_name, source):
    from importlib import import_module
    from pathlib import Path

    from test.helpers import init_shared
    init_shared()
    from modules import modelloader
    restorer_module = import_module(f"modules.{module_name}")
    restorer = getattr(restorer_module, restorer_class)(str(tmp_path))
    helpers = [tmp_path / "detection_Resnet50_Final.pth", tmp_path / "parsing_parsenet.pth"]
    for helper in helpers:
        helper.write_bytes(b"helper")
    (tmp_path / "0-GFPGAN-broken.pth").symlink_to(tmp_path / "missing")
    # GFPGAN historically selects named weights, while CodeFormer permits any custom filename.
    if module_name == "gfpgan_model":
        (tmp_path / "another-model.pth").touch()
        (tmp_path / "codeformer-v0.1.0.pth").touch()
    else:
        (tmp_path / "GFPGANv1.4.pth").touch()
    if source == "mixed":
        (tmp_path / "0-unnamed-custom.pth").touch()
        (tmp_path / official_name).write_bytes(b"mixed")
    if source == "local":
        (tmp_path / custom_name).write_bytes(b"local")

    def acquire(url, *, model_dir, file_name, **kwargs):
        assert source in ("download", "offline")
        assert (url, model_dir, file_name) == (restorer_module.model_url, str(tmp_path), official_name)
        if source == "offline":
            raise OSError("model host unavailable")
        downloaded = tmp_path / file_name
        downloaded.write_bytes(b"download")
        return str(downloaded)

    monkeypatch.setattr(modelloader, "load_file_from_url", acquire)

    def load(path, architecture):
        assert architecture == restorer.name()
        return Path(path).read_bytes()

    monkeypatch.setattr(restorer, "load_spandrel_net", load)
    if source == "offline":
        with pytest.raises(OSError, match="model host unavailable"):
            restorer.load_net()
    else:
        assert restorer.load_net() == source.encode()
    assert all(path.read_bytes() == b"helper" for path in helpers)
