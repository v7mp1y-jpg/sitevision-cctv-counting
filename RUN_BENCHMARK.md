# Run the SiteVision GPU benchmark (10 minutes)

Goal: measure SiteVision speed on your 6GB GPU laptop. Two runs: single-pass and tiled. Send back the two JSON files plus your GPU name.

## Easiest: double-click `run_benchmark.bat` (Windows)

Drop `run_benchmark.bat` into this folder and double-click it. It finds or installs Python, creates the venv outside OneDrive, installs packages, checks the GPU (installs the CUDA torch build if needed), runs both benchmarks, shows the results, and opens the reports folder. If the GPU cannot be detected it runs a CPU fallback benchmark so you still get numbers. Manual steps below if you prefer the terminal.

## Setup (Windows PowerShell or Linux terminal)

```powershell
cd sitevision-benchmark
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install ultralytics opencv-python
```

First run downloads yolo11n.pt (about 6 MB) automatically.

## Run 1: GPU single-pass

```powershell
$env:PYTHONPATH="src"          # Windows PowerShell
# export PYTHONPATH=src        # Linux/macOS
python -m sitevision.benchmark --source data/kl_street.mp4 --device 0 --frames 120 --out reports/fps_gpu_single.json
```

## Run 2: GPU tiled (finds twice the distant people)

```powershell
python -m sitevision.benchmark --source data/kl_street.mp4 --device 0 --tiled --frames 60 --out reports/fps_gpu_tiled.json
```

## GPU name

```powershell
nvidia-smi
```

## Send back

1. `reports/fps_gpu_single.json`
2. `reports/fps_gpu_tiled.json`
3. Your GPU model name from nvidia-smi (for example RTX 2060 6GB)

## GTX 1060 / Pascal notes

- Do not use `--half` (FP16) on GTX 10xx cards: Pascal cc 6.1 runs FP16 at 1:64 of FP32, so FP32 is faster. `--half` helps RTX/Turing and newer.
- Tiled mode on the GPU path batches all crops into one forward pass automatically.
- Extra speed run worth sending: `--tiled --imgsz 512` (about 36% fewer pixels than 640).

```powershell
python -m sitevision.benchmark --source data/kl_street.mp4 --device 0 --tiled --imgsz 512 --frames 60 --out reports/fps_gpu_tiled512.json
```

## Reading the result

- fps_mean at or above 24: real-time for a 24fps camera.
- Below 24: still fine for recorded video, or live with frame skipping.
- Compare tiled vs single: if tiled stays at or above 24, tiled becomes the live default.

## Troubleshooting

- `torch.cuda.is_available()` False: reinstall torch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- No GPU handy: CPU fallback `python -m sitevision.benchmark --source data/kl_street.mp4 --onnx data/yolo11n.onnx` after `pip install onnxruntime opencv-python-headless`.
