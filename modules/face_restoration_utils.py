from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np
import torch

from modules import cache, devices, face_restoration, shared

if TYPE_CHECKING:
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper

logger = logging.getLogger(__name__)

# Checkpoints owned by FaceRestoreHelper for the fixed RetinaFace/ParseNet options below.
_FACE_HELPER_CHECKPOINTS = ("detection_Resnet50_Final.pth", "parsing_parsenet.pth")


def bgr_image_to_rgb_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert a BGR NumPy image in [0..1] range to a PyTorch RGB float32 tensor."""
    assert img.shape[2] == 3, "image must be RGB"
    if img.dtype == "float64":
        img = img.astype("float32")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def rgb_tensor_to_bgr_image(tensor: torch.Tensor, *, min_max=(0.0, 1.0)) -> np.ndarray:
    """
    Convert a PyTorch RGB tensor in range `min_max` to a BGR NumPy image in [0..1] range.
    """
    tensor = tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
    tensor = (tensor - min_max[0]) / (min_max[1] - min_max[0])
    assert tensor.dim() == 3, "tensor must be RGB"
    img_np = tensor.numpy().transpose(1, 2, 0)
    if img_np.shape[2] == 1:  # gray image, no RGB/BGR required
        return np.squeeze(img_np, axis=2)
    return cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)


def create_face_helper(device, model_rootpath=None) -> FaceRestoreHelper:
    from facexlib.detection import retinaface
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    if hasattr(retinaface, 'device'):
        retinaface.device = device
    return FaceRestoreHelper(
        upscale_factor=1,
        face_size=512,
        crop_ratio=(1, 1),
        det_model='retinaface_resnet50',
        save_ext='png',
        use_parse=True,
        device=device,
        model_rootpath=model_rootpath,
    )


def restore_with_face_helper(
    np_image: np.ndarray,
    face_helper: FaceRestoreHelper,
    restore_face: Callable[[torch.Tensor], torch.Tensor],
    device,
) -> np.ndarray:
    """
    Find faces in the image using face_helper, restore them using restore_face, and paste them back into the image.

    `restore_face` should take a cropped face image and return a restored face image.
    """
    from torchvision.transforms.functional import normalize
    np_image = np_image[:, :, ::-1]
    original_resolution = np_image.shape[0:2]

    try:
        logger.debug("Detecting faces...")
        face_helper.clean_all()
        face_helper.read_image(np_image)
        face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        face_helper.align_warp_face()
        logger.debug("Found %d faces, restoring", len(face_helper.cropped_faces))
        for cropped_face in face_helper.cropped_faces:
            cropped_face_t = bgr_image_to_rgb_tensor(cropped_face / 255.0)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

            # An inference error fails the request, like a load error in restore_with_helper: pasting back the
            # unrestored crop would leave faces unrestored while infotext names this restorer.
            with torch.no_grad():
                cropped_face_t = restore_face(cropped_face_t)

            restored_face = rgb_tensor_to_bgr_image(cropped_face_t, min_max=(-1, 1))
            # Round like the reference GFPGAN/CodeFormer post-processing (basicsr tensor2img); astype truncates.
            restored_face = (restored_face * 255.0).round().astype('uint8')
            face_helper.add_restored_face(restored_face)

        logger.debug("Merging restored faces into image")
        face_helper.get_inverse_affine(None)
        img = face_helper.paste_faces_to_input_image()
        img = img[:, :, ::-1]
        if original_resolution != img.shape[0:2]:
            img = cv2.resize(
                img,
                (0, 0),
                fx=original_resolution[1] / img.shape[1],
                fy=original_resolution[0] / img.shape[0],
                interpolation=cv2.INTER_LINEAR,
            )
        logger.debug("Face restoration complete")
    finally:
        face_helper.clean_all()
    return img


class CommonFaceRestoration(face_restoration.FaceRestoration):
    net: torch.Module | None
    model_url: str
    model_download_name: str

    def __init__(self, model_path: str, *, helper_path=None):
        super().__init__()
        self.net = None
        self._net_key = None
        self._face_helper = None
        self._face_helper_key = None
        self._helper_path = helper_path
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)

    @property
    def face_helper(self) -> FaceRestoreHelper:
        # These are the checkpoints selected by FaceRestoreHelper's fixed RetinaFace/ParseNet options.
        # Pass the same directory through facexlib's model_rootpath API.
        root = self._helper_path or shared.cmd_opts.gfpgan_models_path
        device = self.get_device()
        paths = [os.path.join(root, name) for name in _FACE_HELPER_CHECKPOINTS]
        sources = tuple(map(cache.file_cache_key, paths))
        key = (device, sources)
        if self._face_helper is not None and self._face_helper_key == key:
            return self._face_helper

        helper = create_face_helper(device, root)
        loaded_sources = tuple(map(cache.file_cache_key, paths))
        if any(old[1] is not None and old != new for old, new in zip(sources, loaded_sources)):
            raise RuntimeError("Face detector or parser checkpoint changed while loading")

        self._face_helper = helper
        # A cold helper can download its weights. Reuse only after a load whose sources were present throughout.
        self._face_helper_key = key if all(source[1] is not None for source in sources) else None
        return helper

    def send_model_to(self, device):
        if self.net is not None:
            logger.debug("Sending %s to %s", self.net, device)
            self.net.to(device)
        if self._face_helper is not None:
            logger.debug("Sending face helper to %s", device)
            self._face_helper.face_det.to(device)
            self._face_helper.face_parse.to(device)

    def load_restoration_net(self, model_url, download_name, *, allow_unnamed=False):
        from modules import modelloader

        architecture = self.name()
        family = architecture.casefold()
        candidate = None
        # The two restorers may share their directory with each other and the detector/parser.
        for path in shared.walk_files(self.model_path, allowed_extensions=[".pth"]):
            name = os.path.basename(path)
            if name in _FACE_HELPER_CHECKPOINTS or not os.path.isfile(path):
                continue
            label = name.casefold()
            if family in label:
                candidate = path
                break
            # CodeFormer also supports custom filenames. Keep the first in discovery order
            # unless a named CodeFormer checkpoint appears later.
            if allow_unnamed and candidate is None and "gfpgan" not in label:
                candidate = path
        if candidate is None:
            candidate = modelloader.load_file_from_url(model_url, model_dir=self.model_path, file_name=download_name)
        return self.load_spandrel_net(candidate, architecture)

    def load_spandrel_net(self, path, architecture):
        from modules import modelloader

        key = cache.file_cache_key(path)
        descriptor = modelloader.load_spandrel_model(path, device=self.get_device(), expected_architecture=architecture)
        if descriptor.architecture.id != architecture:
            raise ValueError(f"Face restoration checkpoint {path!s} requires {architecture}, got {descriptor.architecture.id}")
        if key[1] is None or cache.file_cache_key(path) != key:
            raise RuntimeError(f"Face restoration checkpoint changed while loading: {path}")
        self._net_key = key
        return descriptor.model

    def get_device(self):
        raise NotImplementedError("get_device must be implemented by subclasses")

    def load_net(self) -> torch.Module:
        raise NotImplementedError("load_net must be implemented by subclasses")

    def restore_with_helper(
        self,
        np_image: np.ndarray,
        restore_face: Callable[[torch.Tensor], torch.Tensor],
    ) -> np.ndarray:
        # Fail the request: returning `np_image` would leave faces unrestored while infotext names this restorer.
        if self.net is None or (self._net_key is not None and cache.file_cache_key(self._net_key[0]) != self._net_key):
            try:
                self.net = self.load_net()
            except Exception as e:
                raise RuntimeError(f"Unable to load {self.name()} face-restoration model: {e}") from e

        failure = None
        try:
            helper = self.face_helper
            device = self.get_device()
            self.send_model_to(device)
            return restore_with_face_helper(np_image, helper, restore_face, device)
        except BaseException as error:
            failure = error
            raise
        finally:
            if shared.opts.face_restoration_unload:
                try:
                    self.send_model_to(devices.cpu)
                except Exception as offload_error:
                    if failure is None:
                        raise
                    failure.add_note(f"Offloading face restoration models also failed: {offload_error}")
