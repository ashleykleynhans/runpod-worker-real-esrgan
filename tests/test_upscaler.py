import numpy as np
import pytest
import torch
from torch.nn import functional as F

import upscaler
from upscaler import (
    SpandrelUpsampler,
    UpscalerLanczos,
    UpscalerNearest,
    find_upscaler,
    load_spandrel_model,
    load_upscalers,
)


class FakeDescriptor:
    """Minimal stand-in for a Spandrel ImageModelDescriptor."""

    def __init__(self, scale=2):
        self.scale = scale
        self.device = torch.device('cpu')
        self.dtype = torch.float32
        self.model = self

    def __call__(self, image):
        return F.interpolate(image, scale_factor=self.scale, mode='nearest')


def test_load_upscalers_discovers_supported_model_files(tmp_path):
    (tmp_path / 'RealESRGAN_x4plus.pth').write_bytes(b'')
    (tmp_path / 'extra.safetensors').write_bytes(b'')
    nested = tmp_path / 'nested'
    nested.mkdir()
    (nested / 'model.pt').write_bytes(b'')
    (tmp_path / 'notes.txt').write_text('not a model')

    upscalers = {item.name: item for item in load_upscalers(str(tmp_path))}

    assert {'RealESRGAN_x4plus', 'model', 'extra', 'Lanczos', 'Nearest'} <= set(upscalers)
    assert 'notes' not in upscalers
    assert upscalers['model'].path == str(nested / 'model.pt')


def test_find_upscaler_strips_extension_and_lists_options(tmp_path):
    (tmp_path / '4x-UltraSharp.pth').write_bytes(b'')

    found = find_upscaler('4x-UltraSharp.pth', str(tmp_path))
    assert found.name == '4x-UltraSharp'
    assert found.path == str(tmp_path / '4x-UltraSharp.pth')

    with pytest.raises(ValueError) as exc_info:
        find_upscaler('missing-model', str(tmp_path))

    message = str(exc_info.value)
    assert 'Unsupported model: missing-model' in message
    assert '4x-UltraSharp' in message
    assert 'Lanczos' in message


def test_resize_upscalers_handle_grayscale_rgb_and_rgba(tmp_path):
    nearest = UpscalerNearest(str(tmp_path)).create_upsampler(None)
    lanczos = UpscalerLanczos(str(tmp_path)).create_upsampler(None)

    gray = np.arange(4, dtype=np.uint8).reshape(2, 2)
    output, mode = nearest.enhance(gray, outscale=2)
    expected = np.repeat(np.repeat(gray, 2, axis=0), 2, axis=1)
    assert mode == 'L'
    np.testing.assert_array_equal(output, expected)

    rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    output, mode = lanczos.enhance(rgb, outscale=3)
    assert output.shape == (9, 15, 3)
    assert mode == 'RGB'

    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    output, mode = nearest.enhance(rgba, outscale=2)
    assert output.shape == (8, 8, 4)
    assert mode == 'RGBA'


def test_spandrel_upsampler_no_tile_and_tiled():
    img = np.random.randint(0, 255, (13, 17, 3), dtype=np.uint8)

    for tile, tile_pad in [(0, 10), (6, 2)]:
        upsampler = SpandrelUpsampler(
            FakeDescriptor(scale=2),
            tile=tile,
            tile_pad=tile_pad,
        )
        output, mode = upsampler.enhance(img, outscale=2)
        assert output.shape == (26, 34, 3)
        assert output.dtype == np.uint8
        assert mode == 'RGB'


def test_spandrel_upsampler_handles_rgba_and_outscale():
    img = np.random.randint(0, 255, (8, 8, 4), dtype=np.uint8)
    upsampler = SpandrelUpsampler(FakeDescriptor(scale=2))

    output, mode = upsampler.enhance(img, outscale=1)
    assert output.shape == (8, 8, 4)
    assert mode == 'RGBA'


def test_load_spandrel_model_rejects_non_image_models(monkeypatch):
    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return object()

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)

    with pytest.raises(ValueError, match='not an image upscaler'):
        load_spandrel_model('model.pth', torch.device('cpu'))
