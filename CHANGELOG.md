# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com),
and this project adheres to [Semantic Versioning](https://semver.org).

## [1.0.0] - 2026-12-18

Release 1.0.0. Hereby declared stable.

## [0.8.3] - 2026-12-18

Release candidate for `1.0.0` (feature-complete CLI + Desktop GUI, PyPI package, and standalone Linux/Windows binaries).

### Added
- **Desktop GUI (`-g` / `--gui`)**: CustomTkinter interface mirroring all CLI flags, with live token streaming, reasoning trace viewer, dark/light themes, masked API key override, and built-in JSON report viewer / CSV exporter.
- **Automated Releases**: CI/CD pipelines for unit tests (under Xvfb), PyPI Trusted Publishing, and standalone Nuitka onefile builds for Linux and Windows.

### Changed
- Decoupled core benchmark engine, telemetry, and reporting into an event-driven architecture independent of CLI/GUI frontends.
- Updated `README.md` with standalone binary and `pip`/`uv` installation instructions.
