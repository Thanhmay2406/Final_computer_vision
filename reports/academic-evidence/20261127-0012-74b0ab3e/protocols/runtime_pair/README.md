# Paired runtime comparison

Experiment `runtime_pair_mediapipe_20261127` compares MediaPipe 0.10.21 with 1.1.0 on the same 300 validation images (50 per gesture). The criteria were written before execution in `pre_registered_protocol.json`. The comparison includes detector coverage/agreement, pixel-relative landmarks, normalized features, ROI boxes, RF/MLP/CNN prediction agreement and accuracy, confidence deltas, and per-image processing latency.

Run the worker once in each runtime. The MediaPipe 0.10.21 run requires the isolated Python 3.11.17 environment used for the recorded experiment; create it with the pinned dependencies before invoking the worker:

```bash
uv venv --python 3.11.17 "$HOME/.venvs/mp01021"
uv pip install --python "$HOME/.venvs/mp01021/bin/python" numpy==1.26.4 pillow==11.1.0 opencv-python==4.11.0.86 mediapipe==0.10.21
"$HOME/.venvs/mp01021/bin/python" verification/runtime_pair/run_runtime_pair.py --runtime 0.10.21 --sample-csv protocols/runtime_pair/sample_manifest.csv --output verification/runtime_pair/mediapipe_0_10_21
~/.venv/bin/python verification/runtime_pair/run_runtime_pair.py --runtime 1.1.0 --sample-csv protocols/runtime_pair/sample_manifest.csv --output verification/runtime_pair/mediapipe_1_1_0
~/.venv/bin/python verification/runtime_pair/analyze_runtime_pair.py
```

The old runtime used a temporary isolated Python 3.11.17 environment with NumPy 1.26.4, Pillow 11.1.0, and MediaPipe 0.10.21. The shared Python 3.14.10 environment supplied MediaPipe 1.1.0 and the verified checkpoints. No shared dependencies were changed.
