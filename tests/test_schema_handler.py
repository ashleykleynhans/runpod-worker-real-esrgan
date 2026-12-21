import base64
import io

import cv2
import numpy as np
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
