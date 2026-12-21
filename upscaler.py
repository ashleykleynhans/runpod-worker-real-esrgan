"""Upscaler registry and model loading for multiple upscaler architectures.

This follows the approach used by Stable Diffusion WebUI: model files are
discovered on disk by filename and their architecture and hyperparameters are
auto-detected with Spandrel. This means any Spandrel-supported architecture
(ESRGAN/RRDBNet, Real-ESRGAN SRVGGNetCompact, SwinIR, HAT, and so on) can be
used by simply placing the model file in the models directory.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from spandrel import ImageModelDescriptor, ModelLoader

from realesrgan import RealESRGANer

logger = logging.getLogger(__name__)

MODEL_EXTENSIONS = ('.pth', '.pt', '.safetensors')

_extra_architectures_loaded = False


def _load_extra_architectures() -> None:
    """Register optional architectures from spandrel_extra_arches if installed.

    This mirrors Stable Diffusion WebUI, which adds these architectures on a
    best-effort basis when the package is available.
    """
    global _extra_architectures_loaded
    if _extra_architectures_loaded:
        return

    _extra_architectures_loaded = True
    try:
        import spandrel
        import spandrel_extra_arches

        if hasattr(spandrel_extra_arches, 'install'):
            spandrel_extra_arches.install()
        else:
            spandrel.MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)
    except ImportError:
        pass
    except Exception as exc:  # pragma: no cover - depends on optional package
        logger.warning('Unable to load spandrel_extra_arches: %s', exc)


def get_device() -> torch.device:
    """Return the CUDA device if available, otherwise the CPU."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_spandrel_model(
    model_path: str,
    device: torch.device,
    half: bool = False,
) -> ImageModelDescriptor:
    """Load an upscaler model and prepare it for inference.

    Args:
        model_path: Path to the model file.
        device: Device to run inference on.
        half: Use half precision when the architecture supports it.

    Returns:
        A Spandrel image model descriptor with the architecture, scale and
        hyperparameters detected from the checkpoint.

    Raises:
        ValueError: If the file is not a RGB image-to-image model.
    """
    _load_extra_architectures()

    descriptor = ModelLoader(device=device).load_from_file(model_path)

    if not isinstance(descriptor, ImageModelDescriptor):
        raise ValueError(
            f'Model {model_path} is not an image upscaler '
            f'(got {type(descriptor).__name__})'
        )

    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ValueError(
            f'Model {model_path} must take 3-channel RGB input and produce '
            f'3-channel output, got {descriptor.input_channels} input channels '
            f'and {descriptor.output_channels} output channels'
        )

    if half:
        if descriptor.supports_half:
            descriptor.to(device=device, dtype=torch.float16)
        else:
            logger.warning(
                'Model %s does not support half precision, falling back to float32',
                model_path,
            )
            descriptor.to(device=device)
    else:
        descriptor.to(device=device)

    descriptor.eval()
    return descriptor


class SpandrelUpsampler(RealESRGANer):
    """RealESRGANer running a model loaded through Spandrel.

    This reuses RealESRGANer's tiling, padding, alpha channel, 16-bit image and
    final outscale handling while allowing any Spandrel-supported architecture.
    """

    def __init__(
        self,
        model_descriptor: ImageModelDescriptor,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 0,
    ) -> None:
        # Initialize the attributes RealESRGANer.enhance relies on without
        # calling RealESRGANer.__init__, which would load the weights again.
        self.scale = model_descriptor.scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None
        self.device = model_descriptor.device
        self.half = model_descriptor.dtype == torch.float16
        self.model = model_descriptor

    @torch.inference_mode()
    def enhance(
        self,
        img: np.ndarray,
        outscale: float | None = None,
        alpha_upsampler: str = 'realesrgan',
    ) -> tuple[np.ndarray, str]:
        """Upscale an image, running all tensor operations in inference mode.

        Spandrel's descriptor returns inference tensors. Running the whole
        enhance path in inference mode allows RealESRGANer's in-place tensor
        operations to work on those tensors.
        """
        return super().enhance(
            img,
            outscale=outscale,
            alpha_upsampler=alpha_upsampler,
        )


class ResizeUpsampler:
    """Upsampler that uses OpenCV interpolation (Lanczos or Nearest).

    Provides the same ``enhance`` interface as ``RealESRGANer`` so it can be
    used as the background upsampler for GFPGAN face enhancement.
    """

    def __init__(self, interpolation: int) -> None:
        self.interpolation = interpolation

    def enhance(
        self,
        img: np.ndarray,
        outscale: float | None = None,
        alpha_upsampler: str = 'realesrgan',
    ) -> tuple[np.ndarray, str]:
        """Resize an image by ``outscale`` using the configured interpolation."""
        if outscale is None:
            outscale = 1

        height, width = img.shape[:2]
        output = cv2.resize(
            img,
            (int(width * outscale), int(height * outscale)),
            interpolation=self.interpolation,
        )

        if img.ndim == 2:
            img_mode = 'L'
        elif img.shape[2] == 4:
            img_mode = 'RGBA'
        else:
            img_mode = 'RGB'

        return output, img_mode


@dataclass
class UpscalerData:
    """Metadata describing an available upscaler model."""

    name: str
    path: str | None
    upscaler: 'Upscaler'
    scale: int = 4


class Upscaler:
    """Base class for upscaler families that discover model files on disk."""

    name = 'Upscaler'

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self.scalers: list[UpscalerData] = []

    def find_models(self, extensions: tuple[str, ...] = MODEL_EXTENSIONS) -> list[str]:
        """Find supported model files in ``model_path``, sorted by path."""
        if not self.model_path or not os.path.isdir(self.model_path):
            return []

        model_paths: list[str] = []
        for root, dirs, files in os.walk(self.model_path):
            dirs.sort()
            for filename in sorted(files):
                if filename.lower().endswith(extensions):
                    model_paths.append(os.path.join(root, filename))
        return model_paths

    def create_upsampler(
        self,
        model_path: str | None,
        *,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: bool = False,
    ) -> SpandrelUpsampler | ResizeUpsampler:
        """Create an upsampler instance for the selected model file."""
        raise NotImplementedError


class SpandrelUpscaler(Upscaler):
    """Discovers and loads any Spandrel-supported upscaler model."""

    name = 'Spandrel'

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__(model_path)
        for path in self.find_models():
            model_name = os.path.splitext(os.path.basename(path))[0]
            self.scalers.append(
                UpscalerData(name=model_name, path=path, upscaler=self)
            )

    def create_upsampler(
        self,
        model_path: str | None,
        *,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: bool = False,
    ) -> SpandrelUpsampler:
        if model_path is None:
            raise ValueError('A model path is required to load a Spandrel model')

        descriptor = load_spandrel_model(
            model_path,
            device=get_device(),
            half=half,
        )
        return SpandrelUpsampler(
            descriptor,
            tile=tile,
            tile_pad=tile_pad,
            pre_pad=pre_pad,
        )


class UpscalerLanczos(Upscaler):
    """Built-in Lanczos upscaler."""

    name = 'Lanczos'

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__(model_path)
        self.scalers = [UpscalerData('Lanczos', None, self, scale=1)]

    def create_upsampler(
        self,
        model_path: str | None,
        *,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: bool = False,
    ) -> ResizeUpsampler:
        return ResizeUpsampler(cv2.INTER_LANCZOS4)


class UpscalerNearest(Upscaler):
    """Built-in nearest-neighbour upscaler."""

    name = 'Nearest'

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__(model_path)
        self.scalers = [UpscalerData('Nearest', None, self, scale=1)]

    def create_upsampler(
        self,
        model_path: str | None,
        *,
        tile: int = 0,
        tile_pad: int = 10,
        pre_pad: int = 0,
        half: bool = False,
    ) -> ResizeUpsampler:
        return ResizeUpsampler(cv2.INTER_NEAREST)


def load_upscalers(model_path: str) -> list[UpscalerData]:
    """Return all available upscalers, including models found on disk."""
    upscalers: list[Upscaler] = [
        UpscalerLanczos(model_path),
        UpscalerNearest(model_path),
        SpandrelUpscaler(model_path),
    ]

    data: list[UpscalerData] = []
    seen_names: set[str] = set()
    for upscaler in upscalers:
        for scaler in upscaler.scalers:
            if scaler.name in seen_names:
                logger.warning(
                    'Skipping duplicate model name %s (%s)',
                    scaler.name,
                    scaler.path,
                )
                continue
            seen_names.add(scaler.name)
            data.append(scaler)

    return data


def find_upscaler(model_name: str, model_path: str) -> UpscalerData:
    """Find an upscaler by name, raising a helpful error if it is unknown."""
    if model_name.lower().endswith(MODEL_EXTENSIONS):
        model_name = os.path.splitext(model_name)[0]

    upscalers = load_upscalers(model_path)
    for upscaler in upscalers:
        if upscaler.name == model_name:
            return upscaler

    available = ', '.join(sorted(upscaler.name for upscaler in upscalers)) or 'none'
    raise ValueError(
        f'Unsupported model: {model_name}. '
        f'Available models: {available}'
    )
