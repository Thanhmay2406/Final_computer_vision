# Consent-based video capture and annotation

`scripts/capture_labeled_video.py` records a local MP4 and frame-aligned label intervals. It does not run during tests or application startup. It opens a camera only after the operator supplies `--consent` and types the exact confirmation `YES` at the prompt.

Before a session, obtain informed consent from every person who may appear in frame. Use a pseudonymous subject ID (for example, `sub-001`), do not enter names or contact information, and store output only in an access-controlled local directory. The tool does not upload the video.

From the repository root, run:

```bash
python scripts/capture_labeled_video.py --consent --subject-id sub-001 --session-id session-001 --output-dir data/consented_sessions/sub-001/session-001
```

The preview window accepts `0`–`5` for the six gesture classes, `n` for no hand, `t` for a gesture transition, `o` for an out-of-set gesture, and `q` to stop. Each label applies from its keypress until the next label key. Unlabeled frames before the first label remain in the video and outside labeled intervals. The output contains `capture.mp4` and `annotations.json`, including resolution, FPS, frame count, anonymous subject/session IDs, consent confirmation, and start/end frame and time for each labeled interval.

This tool prepares data for a later locked-checkpoint evaluation; it does not itself score recognition quality or establish W1/W2/W3 results. Review the annotations for missed transition boundaries before using the session, keep subjects disjoint across development and final evaluation, and record the checkpoint hash and evaluation protocol before inspecting recognition results.
