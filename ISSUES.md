# Known Issues & Future Enhancements

## User Interface & Experience
- **TTS Word-by-Word Sync**: Currently, the UI relies on a `QTimer` to visually pace the text streaming with the audio playback, but it is not perfectly synchronized. In the future, we need to replace this with a proper phoneme-timed audio buffer or use a TTS engine API that emits exact millisecond timestamps for every generated word to achieve perfect UI highlighting/syncing.

## AI & Logic
- **Small Model Hallucinations**: The `Qwen2.5-0.5B` model occasionally confuses nouns in factual RAG context (e.g. "Yash was built by Orvis"). Upgrading to the 1.5B or 3B parameter model will easily resolve this.
