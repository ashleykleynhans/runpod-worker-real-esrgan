# Changelog

All notable changes to this project will be documented in this file.

## [2.0.6] - 2026-12-21

### Added
- Support multiple upscaler architectures via Spandrel with automatic architecture and scale detection, model discovery from `/workspace/models/ESRGAN`, and custom model support
- Built-in Lanczos and Nearest upscalers
- Default models `realesr-animevideov3`, `realesr-general-x4v3`, `realesr-general-wdn-x4v3`, `4x-UltraSharp`, and `lollypop`

### Changed
- Migrate dependency management from `requirements.txt` to uv with `pyproject.toml` and `uv.lock`
- Enforce a 3-day minimum package age with uv `exclude-newer` to reduce supply chain risk
- Use pinned uv 0.13.15 in the Docker image and run the worker with the project virtualenv Python
- Update docs and bump version to 2.0.6
