# Upscaler | Runpod Serverless Worker

This is the source code for a [Runpod](https://runpod.io?ref=2xxro4sy)
Serverless worker for image upscaling and face enhancement using
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and other
Spandrel-supported upscaler models.

## Models

Just like [stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui),
the worker discovers upscaler models by filename and auto-detects their
architecture and scale with [Spandrel](https://github.com/chaiNNer-org/spandrel).
This means any Spandrel-supported architecture (ESRGAN/RRDBNet,
Real-ESRGAN SRVGGNetCompact, SwinIR, Swin2SR, HAT, and others) can be used.

The following models are available by default:

* RealESRGAN_x2plus
* RealESRGAN_x4plus
* RealESRNet_x4plus
* RealESRGAN_x4plus_anime_6B
* realesr-animevideov3
* realesr-general-x4v3
* realesr-general-wdn-x4v3
* 4x-UltraSharp
* lollypop

The built-in `Lanczos` and `Nearest` resizers are also available.

### Adding custom models

Place any Spandrel-supported `.pth`, `.pt`, or `.safetensors` model file in
`/workspace/models/ESRGAN` in the Docker container (or `models/ESRGAN` relative
to the directory you run `handler.py` from locally) and use the filename without
its extension as the `model` value. For example,
`/workspace/models/ESRGAN/4x_NMKD-Siax_200k.pth` is selected with
`"model": "4x_NMKD-Siax_200k"`.

## Testing

1. [Local Testing](docs/testing/local.md)
2. [Runpod Testing](docs/testing/runpod.md)

## Building the Docker image that will be used by the Serverless Worker

1. [Building the Image](docs/building.md)

## API

The worker provides an API for inference. The API payload looks like this:

```json
{
  "input": {
    "source_image": "base64 encoded source image content",
    "model": "RealESRGAN_x4plus",
    "scale": 2,
    "face_enhance": true,
    "tile": 0,
    "tile_pad": 10,
    "pre_pad": 0,
    "half": false
  }
}
```

`source_image` is required. All other fields are optional, with `model`
defaulting to `RealESRGAN_x4plus` and `scale` defaulting to `2`.

## Serverless Handler

The serverless handler (`handler.py`) is a Python script that handles
inference requests. It defines a function `handler(event)` that takes an
inference request, runs the inference using the selected upscaler model, and
returns the output as a JSON response in the following format:

```json
{
  "output": {
    "image": "base64 encoded output image"
  }
}
```

If inference fails, the output contains an `error` traceback and `refresh_worker` set to `true`.

## Acknowledgements

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) for the Real-ESRGAN models and upscaling utilities
- [Real-ESRGAN (ai-forever)](https://github.com/ai-forever/Real-ESRGAN)
- [BasicSR](https://github.com/XPixelGroup/BasicSR)
- [Spandrel](https://github.com/chaiNNer-org/spandrel) for model architecture detection and loading
- [GFPGAN](https://github.com/TencentARC/GFPGAN) for face enhancement
- [stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) for the upscaler discovery approach

## Community and Contributing

Pull requests and issues on [GitHub](https://github.com/ashleykleynhans/runpod-worker-real-esrgan)
are welcome. Bug fixes and new features are encouraged.

## Appreciate my work?

<a href="https://www.buymeacoffee.com/ashleyk" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" style="height: 60px !important;width: 217px !important;" ></a>
