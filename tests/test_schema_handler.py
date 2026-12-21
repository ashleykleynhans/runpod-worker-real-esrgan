import base64
import importlib
import io
import os
import sys
import types

import cv2
import numpy as np
import pytest
from PIL import Image
from runpod.serverless.utils.rp_validator import validate

import handler
from schemas.input import INPUT_SCHEMA


def test_input_schema_accepts_custom_model_names():
    result = validate(
        {
            'source_image': 'base64-image',
            'model': 'CustomModel',
        },
        INPUT_SCHEMA,
    )

    assert 'errors' not in result
    validated = result['validated_input']
    assert validated['model'] == 'CustomModel'
    assert validated['scale'] == 2
    assert validated['face_enhance'] is False
    assert validated['tile'] == 0
    assert validated['tile_pad'] == 10
    assert validated['pre_pad'] == 0
    assert validated['half'] is False


def test_volume_path_uses_workspace_when_build_env_is_set(monkeypatch):
    monkeypatch.setenv('WORKER_BUILD_ENV', 'docker')
    importlib.reload(handler)
    assert handler.VOLUME_PATH == '/workspace'

    monkeypatch.delenv('WORKER_BUILD_ENV', raising=False)
    importlib.reload(handler)
    assert handler.VOLUME_PATH == os.getcwd()


def test_upscale_with_builtin_upscaler(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))

    source_path = tmp_path / 'source.png'
    source = np.zeros((16, 12, 3), dtype=np.uint8)
    cv2.imwrite(str(source_path), source)

    encoded = handler.upscale(str(source_path), '.png', model_name='Lanczos', outscale=2)
    output = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert output.size == (24, 32)


def test_upscale_handles_jpeg_and_rejects_unsupported_extensions(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))

    source_path = tmp_path / 'source.jpg'
    cv2.imwrite(str(source_path), np.zeros((8, 8, 3), dtype=np.uint8))

    encoded = handler.upscale(str(source_path), '.jpg', model_name='Lanczos', outscale=2)
    output = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert output.format == 'JPEG'
    assert output.size == (16, 16)

    with pytest.raises(ValueError, match='Unsupported image type'):
        handler.upscale(str(source_path), '.bmp', model_name='Lanczos', outscale=2)


def test_upscale_raises_for_corrupt_source_image(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))

    source_path = tmp_path / 'corrupt.png'
    source_path.write_bytes(b'not an image')

    with pytest.raises(RuntimeError, match='is corrupt'):
        handler.upscale(str(source_path), '.png', model_name='Lanczos', outscale=2)


def test_upscale_with_face_enhance_uses_gfpgan(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))

    captured = {}

    class FakeGFPGANer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def enhance(self, img, **kwargs):
            captured['enhance_kwargs'] = kwargs
            return None, None, img

    fake_module = types.ModuleType('gfpgan')
    fake_module.GFPGANer = FakeGFPGANer
    monkeypatch.setitem(sys.modules, 'gfpgan', fake_module)

    source_path = tmp_path / 'source.png'
    cv2.imwrite(str(source_path), np.zeros((8, 8, 3), dtype=np.uint8))

    encoded = handler.upscale(
        str(source_path),
        '.png',
        model_name='Lanczos',
        outscale=2,
        face_enhance=True,
    )
    output = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert output.size == (8, 8)
    assert captured['model_path'] == handler.GFPGAN_MODEL_PATH
    assert captured['upscale'] == 2
    assert captured['arch'] == 'clean'
    assert captured['channel_multiplier'] == 2
    assert captured['bg_upsampler'] is not None
    assert captured['enhance_kwargs'] == {
        'has_aligned': False,
        'only_center_face': False,
        'paste_back': True,
    }


def test_upscale_wraps_runtime_errors(tmp_path, monkeypatch):
    class RaisingUpsampler:
        def enhance(self, img, outscale=None):
            raise RuntimeError('boom')

    class FakeUpscaler:
        def create_upsampler(self, *args, **kwargs):
            return RaisingUpsampler()

    fake_data = types.SimpleNamespace(path=None, upscaler=FakeUpscaler())
    monkeypatch.setattr(handler, 'find_upscaler', lambda name, path: fake_data)

    source_path = tmp_path / 'source.png'
    cv2.imwrite(str(source_path), np.zeros((8, 8, 3), dtype=np.uint8))

    with pytest.raises(RuntimeError, match='boom'):
        handler.upscale(str(source_path), '.png', model_name='Fake')


def test_determine_file_extension():
    assert handler.determine_file_extension('/9j/abc') == '.jpg'
    assert handler.determine_file_extension('iVBORw0Kgabc') == '.png'
    assert handler.determine_file_extension('unknown-format') == '.png'
    assert handler.determine_file_extension(None) == '.png'


def test_upscaling_api_returns_image_and_cleans_up(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    tmp_path_models = tmp_path / 'tmp'
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))
    monkeypatch.setattr(handler, 'TMP_PATH', str(tmp_path_models))

    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    source_image = base64.b64encode(encoded.tobytes()).decode('utf-8')

    result = handler.upscaling_api(
        {
            'source_image': source_image,
            'model': 'Lanczos',
            'scale': 2,
            'face_enhance': False,
            'tile': 0,
            'tile_pad': 10,
            'pre_pad': 0,
            'half': False,
        }
    )

    assert 'image' in result
    assert os.listdir(tmp_path_models) == []


def test_upscaling_api_returns_error_for_unknown_model(tmp_path, monkeypatch):
    models_path = tmp_path / 'models'
    models_path.mkdir()
    monkeypatch.setattr(handler, 'MODELS_PATH', str(models_path))
    monkeypatch.setattr(handler, 'TMP_PATH', str(tmp_path / 'tmp'))

    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    source_image = base64.b64encode(encoded.tobytes()).decode('utf-8')

    result = handler.upscaling_api(
        {
            'source_image': source_image,
            'model': 'DoesNotExist',
            'scale': 2,
            'face_enhance': False,
            'tile': 0,
            'tile_pad': 10,
            'pre_pad': 0,
            'half': False,
        }
    )

    assert 'error' in result
    assert result['refresh_worker'] is True
    assert 'Unsupported model: DoesNotExist' in result['error']


def test_handler_returns_validation_errors():
    result = handler.handler({'input': {}})

    assert 'errors' in result


def test_handler_calls_upscaling_api(monkeypatch):
    monkeypatch.setattr(handler, 'upscaling_api', lambda data: {'image': data['model']})

    result = handler.handler(
        {
            'input': {
                'source_image': 'base64-image',
                'model': 'Lanczos',
            }
        }
    )

    assert result == {'image': 'Lanczos'}
