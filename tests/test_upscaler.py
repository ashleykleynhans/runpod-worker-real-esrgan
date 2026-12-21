import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from spandrel import ImageModelDescriptor
from torch.nn import functional as F

import upscaler
from upscaler import (
    SpandrelUpsampler,
    SpandrelUpscaler,
    Upscaler,
    UpscalerLanczos,
    UpscalerNearest,
    find_upscaler,
    get_device,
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


def make_mock_descriptor(
    input_channels=3,
    output_channels=3,
    supports_half=True,
):
    descriptor = MagicMock(spec=ImageModelDescriptor)
    descriptor.input_channels = input_channels
    descriptor.output_channels = output_channels
    descriptor.supports_half = supports_half
    descriptor.scale = 2
    descriptor.device = torch.device('cpu')
    descriptor.dtype = torch.float32
    return descriptor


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


def test_load_upscalers_skips_duplicate_names(tmp_path):
    (tmp_path / 'Lanczos.pth').write_bytes(b'')

    upscalers = load_upscalers(str(tmp_path))
    lanczos = [item for item in upscalers if item.name == 'Lanczos']

    assert len(lanczos) == 1
    assert lanczos[0].path is None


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

    output, mode = nearest.enhance(gray)
    assert output.shape == gray.shape
    assert mode == 'L'

    rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    output, mode = lanczos.enhance(rgb, outscale=3)
    assert output.shape == (9, 15, 3)
    assert mode == 'RGB'

    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    output, mode = nearest.enhance(rgba, outscale=2)
    assert output.shape == (8, 8, 4)
    assert mode == 'RGBA'


def test_find_models_handles_missing_paths(tmp_path):
    assert Upscaler(None).find_models() == []
    assert Upscaler(str(tmp_path / 'missing')).find_models() == []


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


def test_get_device_returns_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert get_device() == torch.device('cpu')


def test_spandrel_upscaler_create_upsampler(monkeypatch):
    descriptor = FakeDescriptor(scale=2)
    monkeypatch.setattr(upscaler, 'load_spandrel_model', lambda *args, **kwargs: descriptor)

    upsampler = SpandrelUpscaler().create_upsampler(
        'model.pth',
        tile=4,
        tile_pad=2,
        pre_pad=1,
        half=True,
    )

    assert isinstance(upsampler, SpandrelUpsampler)
    assert upsampler.scale == 2
    assert upsampler.tile_size == 4
    assert upsampler.tile_pad == 2
    assert upsampler.pre_pad == 1

    with pytest.raises(ValueError, match='A model path is required'):
        SpandrelUpscaler().create_upsampler(None)


def test_load_extra_architectures_skips_when_already_loaded(monkeypatch):
    monkeypatch.setattr(upscaler, '_extra_architectures_loaded', True)
    upscaler._load_extra_architectures()


def test_load_extra_architectures_handles_import_error(monkeypatch):
    monkeypatch.setattr(upscaler, '_extra_architectures_loaded', False)
    monkeypatch.setitem(sys.modules, 'spandrel_extra_arches', None)
    upscaler._load_extra_architectures()


def test_load_extra_architectures_calls_install(monkeypatch):
    monkeypatch.setattr(upscaler, '_extra_architectures_loaded', False)
    calls = []
    fake_arches = types.ModuleType('spandrel_extra_arches')
    fake_arches.install = lambda: calls.append(True)
    monkeypatch.setitem(sys.modules, 'spandrel_extra_arches', fake_arches)

    upscaler._load_extra_architectures()

    assert calls == [True]


def test_load_extra_architectures_registers_registry_fallback(monkeypatch):
    monkeypatch.setattr(upscaler, '_extra_architectures_loaded', False)
    fake_arches = types.ModuleType('spandrel_extra_arches')
    extra = [object()]
    fake_arches.EXTRA_REGISTRY = extra
    monkeypatch.setitem(sys.modules, 'spandrel_extra_arches', fake_arches)

    import spandrel

    added = []
    monkeypatch.setattr(spandrel.MAIN_REGISTRY, 'add', lambda *args: added.extend(args))

    upscaler._load_extra_architectures()

    assert added == extra


def test_load_spandrel_model_rejects_non_image_models(monkeypatch):
    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return object()

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)

    with pytest.raises(ValueError, match='not an image upscaler'):
        load_spandrel_model('model.pth', torch.device('cpu'))


def test_load_spandrel_model_rejects_wrong_channel_count(monkeypatch):
    descriptor = make_mock_descriptor(input_channels=4)

    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return descriptor

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)

    with pytest.raises(ValueError, match='must take 3-channel RGB'):
        load_spandrel_model('model.pth', torch.device('cpu'))


def test_load_spandrel_model_full_precision(monkeypatch):
    descriptor = make_mock_descriptor()

    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return descriptor

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)
    device = torch.device('cpu')

    result = load_spandrel_model('model.pth', device=device, half=False)

    assert result is descriptor
    descriptor.to.assert_called_once_with(device=device)
    descriptor.eval.assert_called_once()


def test_load_spandrel_model_uses_half_precision_when_supported(monkeypatch):
    descriptor = make_mock_descriptor(supports_half=True)

    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return descriptor

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)
    device = torch.device('cpu')

    load_spandrel_model('model.pth', device=device, half=True)

    descriptor.to.assert_called_once_with(device=device, dtype=torch.float16)
    descriptor.eval.assert_called_once()


def test_load_spandrel_model_falls_back_when_half_unsupported(monkeypatch, caplog):
    descriptor = make_mock_descriptor(supports_half=False)

    class DummyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_from_file(self, path):
            return descriptor

    monkeypatch.setattr(upscaler, 'ModelLoader', DummyLoader)
    device = torch.device('cpu')

    load_spandrel_model('model.pth', device=device, half=True)

    descriptor.to.assert_called_once_with(device=device)
    assert 'does not support half precision' in caplog.text
