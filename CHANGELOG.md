# Changelog

All notable changes to this project will be documented in this file.

## [3.2.3] - 2026-12-28

### Security
- Run workflow lockfile verification before all other CI jobs and lock the verify action
- Trigger CI when workflow files change

### Changed
- Refresh uv.lock transitive dependencies (boto3, botocore, cuda-pathfinder, fastapi, fastapi-cli, httpcore2, httpx2, imageio, markdown, pygments, s3transfer)
- Keep PyTorch 2.14.1 and torchvision 0.29.1 as the latest cu130 releases
- Keep python-dotenv 1.2.4 because 1.2.5 was published within the 3-day cooldown
- Keep uv 0.14.0 and the pinned action versions as the latest releases

## [3.2.2] - 2026-12-23

### Security
- Add GitHub Actions workflow dependency lockfile at `.github/workflows/actions.lock`
- Pin workflow actions to their latest releases (checkout 7.0.1, setup-buildx-action 4.4.1, login-action 4.8.0, upload-artifact 7.0.2)

### Changed
- Refresh uv.lock transitive dependencies (boto3, botocore, cuda-pathfinder, filelock, nvidia-nvjitlink, protobuf, python-multipart, starlette, typer)
- Bump uv from 0.13.15 to 0.14.0 in the Docker image and docker-bake
- Keep PyTorch 2.14.1 and torchvision 0.29.1 as the latest cu130 releases

## [3.2.1] - 2026-12-23

### Changed
- Upgrade CUDA base image to 13.0.3 and PyTorch to 2.14.1 with torchvision 0.29.1 on the cu130 index
- Restrict RunPod allowed CUDA versions to 13.0-13.4
- Bump version to 3.2.1

### Fixed
- Resolve RunPod Hub test failure in the GPU health check by moving off the CUDA 12.9 image

## [3.2.0] - 2026-12-23

### Changed
- Upgrade CUDA base image to 12.9.2 and PyTorch to 2.13.0 with torchvision 0.28.0 to address CVE-2025-3000 and allow setuptools 83.0.0 or newer for CVE-2026-59890
- Remove the unused torchaudio dependency
- Update Dependabot ignores for the cu129 index
- Require CUDA 12.9 or newer in RunPod Hub
- Bump version to 3.2.0

## [3.1.0] - 2026-12-21

### Added
- Add timing output to the upscale example scripts

### Changed
- Upgrade CUDA base image to 12.8.1 and PyTorch to 2.11.0 with torchvision 0.26.0 and torchaudio 2.11.0
- Require CUDA 12.8 or newer in RunPod Hub and allow up to CUDA 13.4
- Update Runpod Hub title and description
- Ignore incompatible Dependabot updates for CUDA 12.8
- Bump version to 3.1.0

## [3.0.0] - 2026-12-21

### Added
- Support multiple upscaler architectures via Spandrel with automatic architecture and scale detection, model discovery from `/workspace/models/ESRGAN`, and custom model support
- Built-in Lanczos and Nearest upscalers
- Default models `realesr-animevideov3`, `realesr-general-x4v3`, `realesr-general-wdn-x4v3`, `4x-UltraSharp`, and `lollypop`
- Unit test suite for upscaler discovery, resize upscalers, Spandrel wrapper, input schema, and handler error paths with 100% coverage

### Changed
- Migrate dependency management from `requirements.txt` to uv with `pyproject.toml` and `uv.lock`
- Enforce a 3-day minimum package age with uv `exclude-newer` to reduce supply chain risk
- Use pinned uv 0.13.15 in the Docker image and run the worker with the project virtualenv Python
- Upgrade Python to 3.12
- Update dependencies to latest compatible versions, including Runpod SDK 2.5.0
- Bump GitHub Actions workflow dependencies to latest versions
- Run test coverage by default with pytest
- Update docs and bump version to 3.0.0

## [2.0.5] - 2026-02-13

### Added
- Added support for CUDA 13.0 in RunPod Hub

### Changed
- Increased RunPod Hub test timeout from 10 seconds to 30 seconds
- Bumped release version and Docker image

## [2.0.4] - 2026-02-13

### Changed
- Improved GitHub workflow

## [2.0.3] - 2025-10-24

### Added
- Added GitHub Docker image build workflow

### Changed
- Switched Docker image publishing to GitHub Container Registry
- Bumped Docker image

### Fixed
- Attempted to fix installation issue

## [2.0.1] - 2025-10-24

### Added
- Allowed CUDA 12.9 in RunPod Hub

### Changed
- Updated README

## [2.0.0] - 2025-06-14

### Added
- Added RunPod Hub configuration and `WORKER_BUILD_ENV` support
- Added funding configuration

### Changed
- Bumped CUDA to version 12.4 and PyTorch to version 2.6.0
- Renamed `rp_handler.py` to `handler.py`
- Removed support for network volumes
- Bumped RunPod SDK to version 1.7.11 and updated requirements
- Updated docs and fixed local testing

## [1.1.4] - 2023-12-01

### Added
- Added example script and updated docs

### Changed
- Changed Docker `CMD` to `ENTRYPOINT` to suppress the Nvidia notice
- Improved error handling and bumped RunPod SDK to latest version
- Removed virtualenv usage

## [1.1.2] - 2023-10-24

### Changed
- Bumped Docker image

### Fixed
- Improved error handling when the source image is invalid

## [1.1.1] - 2023-10-24

### Changed
- Use `python3` instead of `python`
- Bumped Docker image

## [1.1.0] - 2023-10-24

### Added
- Added support for half precision

### Changed
- Updated paths
- Installed the correct version of PyTorch
- General cleanup

## [1.0.4] - 2023-10-24

### Added
- Added support for `4x-UltraSharp` and `lollypop` models

### Changed
- Added `rp_handler.py` to the container from the local build context
- Bumped RunPod SDK to latest version
- Updated README and docs

### Fixed
- Fail jobs that cause exceptions

## [1.0.3] - 2023-07-15

### Added
- Added support for standalone containers without a network volume

### Changed
- Updated README

### Fixed
- Exit the polling loop when the job fails

## [1.0.2] - 2023-07-13

### Added
- Added input validation

### Changed
- Changed temporary path to the network volume

### Fixed
- Improved error handling and validation
- Cast values to strings so they can be serialized

## [1.0.1] - 2023-07-13

### Fixed
- Default to PNG when the image extension cannot be determined

## [1.0.0] - 2023-07-12

### Added
- Initial release of the RunPod Serverless worker for Real-ESRGAN image upscaling
- Support for additional inference parameters, input validation, and pre-downloaded workspace models
- Docker image, test payload generator, and documentation
