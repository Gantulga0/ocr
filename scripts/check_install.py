"""Post-install self-check:  python scripts/check_install.py
Verifies Python, packages, model files and runs the full pipeline on a sample image."""
import os, sys, platform, importlib, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ok = True
def say(flag, msg):
    global ok
    ok &= flag; print(("  [OK]   " if flag else "  [FAIL] ") + msg)

print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
say(sys.version_info >= (3, 10), "Python >= 3.10")
for mod, pip_name in (("torch", "torch"), ("ultralytics", "ultralytics"), ("cv2", "opencv-python"), ("gradio", "gradio"), ("numpy", "numpy"), ("PIL", "pillow"), ("yaml", "pyyaml")):
    try:
        m = importlib.import_module(mod); say(True, f"{pip_name} {getattr(m, '__version__', '')}")
    except Exception as e:
        say(False, f"{pip_name}: {e}  ->  pip install {pip_name}")
try:
    import torch
    dev = "cuda" if torch.cuda.is_available() else ("mps (unused, CPU is used)" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    print(f"  device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
except Exception:
    pass
for f, min_mb in (("models/plate_det_yolo11n.pt", 4), ("models/plate_rec_crnn.pt", 30)):
    p = os.path.join(ROOT, f); size = os.path.getsize(p) / 2**20 if os.path.exists(p) else 0
    say(size >= min_mb, f"{f} ({size:.1f} MB)" + ("" if size >= min_mb else "  -> missing or a Git-LFS pointer; re-clone or download the weights"))
if ok:
    import cv2
    from mn_alpr.pipeline import ALPR
    a = ALPR(); img = cv2.imread(os.path.join(ROOT, "samples/sample_single_line.jpg"))
    a.process_frame(img); t0 = time.perf_counter(); r, _ = a.process_frame(img); dt = (time.perf_counter() - t0) * 1e3
    say(bool(r) and r[0]["valid"], f"sample read: {[x['pretty'] for x in r]} in {dt:.0f} ms")
print("\nALL CHECKS PASSED - run:  python app/gradio_app.py   then open http://127.0.0.1:7860" if ok else "\nSome checks failed (see above).")
sys.exit(0 if ok else 1)
