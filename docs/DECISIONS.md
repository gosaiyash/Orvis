# Orvis Architecture & Implementation Decisions

This file records significant design and technology choices, along with benchmarks that validate them.

## Phase 0
- **Python Version**: 3.11 was selected due to library compatibility (e.g., ctranslate2/faster-whisper wheels are more reliable on 3.11 than 3.12).
- **TTS Library**: `piper-tts` pip package installation fails on Windows Python 3.11 (`piper-phonemize` issue). Decided to remove `piper-tts` from requirements.txt and will use `piper.exe` subprocess instead as allowed by the spec.
