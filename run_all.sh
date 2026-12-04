#!/usr/bin/env bash
# Run the whole project on your own clip, start to finish.
# Usage (from the valorant-hpc folder, with the venv activated):
#     bash run_all.sh
# Re-run later without retraining:
#     SKIP_TRAIN=1 bash run_all.sh

set -e  # stop at the first error

# ----- settings: edit these -----
CLIP="clips/my_clip.mp4"   # your 32-second ace
FRAMES=600                 # frames the benchmark loads into RAM (~3.7 GB at 1080p)
TRAIN_STEPS=4000
# --------------------------------

if [ ! -f "$CLIP" ]; then
  echo "Can't find $CLIP. Put your clip there (no spaces in the name) or edit CLIP in run_all.sh."
  exit 1
fi

echo "=== 1/9  GPU check ==="
python -c "import torch; ok=torch.cuda.is_available(); print('CUDA available:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none')"

echo "=== 2/9  Correctness tests ==="
pytest -q tests/

echo "=== 3/9  Minimap calibration ==="
python scripts/calibrate_roi.py --video "$CLIP" --time 10
echo
echo ">>> Open results/roi_check.png and results/roi_crop.png."
echo ">>> If the yellow box is NOT exactly on the minimap, press Ctrl+C now, fix"
echo ">>> minimap_roi in configs/default.yaml, and run this script again."
read -r -p ">>> Box looks right? Press Enter to continue... "

echo "=== 4/9  Synthetic training data preview ==="
python scripts/make_synthetic.py --frames 600

if [ "${SKIP_TRAIN:-0}" = "1" ] && [ -f checkpoints/minimapnet.pt ]; then
  echo "=== 5/9  Training skipped (using checkpoints/minimapnet.pt) ==="
else
  echo "=== 5/9  Training the detector (10-20 min) ==="
  python scripts/train.py --steps "$TRAIN_STEPS" --workers 0
fi

echo "=== 6/9  Benchmarks: optimization ladder, batch sweep, kernel test, full-frame ablation ==="
python scripts/benchmark.py --video "$CLIP" --frames "$FRAMES"
python scripts/benchmark.py --video "$CLIP" --frames "$FRAMES" --sweep-batch 1 2 4 8 16 32 64
python scripts/benchmark.py --kernel-bench
python scripts/benchmark.py --video "$CLIP" --frames "$FRAMES" --transfer full --modes 7 --out results/ablation_full_frame

echo "=== 7/9  Charts ==="
python scripts/plot_results.py

echo "=== 8/9  Profiling (open trace.json files at https://ui.perfetto.dev) ==="
python scripts/profile_pipeline.py --video "$CLIP" --mode naive
python scripts/profile_pipeline.py --video "$CLIP" --mode optimized

echo "=== 9/9  Demo video ==="
python scripts/run_demo.py --video "$CLIP" --checkpoint checkpoints/minimapnet.pt
if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y -loglevel error -i results/demo/annotated.mp4 -i "$CLIP" -map 0:v -map 1:a? \
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest results/demo/annotated_with_audio.mp4
  echo "Demo with your stream audio: results/demo/annotated_with_audio.mp4"
else
  echo "ffmpeg not found: demo is silent. Install with 'winget install ffmpeg' to add audio."
fi

echo
echo "Done! Look in:"
echo "  results/benchmark.csv, results/system.json    -> numbers for your results table"
echo "  results/figures/*.png                          -> charts for slides"
echo "  results/profile_*/trace.json, top_kernels.txt  -> profiling screenshots"
echo "  results/ablation_full_frame/benchmark.csv      -> crop vs full-frame upload"
echo "  results/demo/                                  -> demo video, tracks.csv, heatmap.png"