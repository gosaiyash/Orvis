# Orvis Progress

## Done
- [x] Phase 0: Foundations & Verification Harness
- [x] Phase 1: LLM engine & CLI chat
- [x] Phase 2: TTS & STT (Headless audio)
- [x] Phase 3: System Prompts, Routing, Battery & Events
- [x] Phase 4: Desktop RAG – Parsers & Crawlers
- [x] Phase 5: Desktop RAG – Vector Store & Chunking
- [x] Phase 6: Desktop RAG – Search & Assembly
- [x] Phase 7: App Framework & Main Window (PySide6)
- [x] Phase 8: Orvis Avatar & Custom Views

## In Progress
- [x] Phase 9: System Integration & Voice Wake

## Next
- Complete!

### Phase 9 Plan
**Focus:** `orvis.core.voice_wake` and system polishing.
**Steps:**
1. Implement Voice Input in the UI (Push-to-talk or hotkey).
2. Hook up the `WhisperSTT` engine from Phase 2 into the PySide6 UI.
3. Pass the transcribed voice audio into the `Router` as user input.
4. Run final Gate 9 verification checks.
