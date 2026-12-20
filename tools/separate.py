"""Offline vocal stems (Demucs) for the test set: stands in for a vocal-only desk feed.
    python tools/separate.py DATA"""
import subprocess, sys
from pathlib import Path
import numpy as np, torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

data = Path(sys.argv[1])
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = get_model("htdemucs"); m.eval()
for f in sorted((data/"mp3").glob("*.mp3")):
    out = data/"vocals"/(f.stem + ".flac")
    if out.exists():
        continue
    raw = subprocess.run(["ffmpeg","-v","error","-i",str(f),"-ac","2","-ar","44100","-f","f32le","-"],capture_output=True,check=True).stdout
    x = torch.from_numpy(np.frombuffer(raw,np.float32).reshape(-1,2).T.copy())
    ref = x.mean(0); mu, sd = ref.mean(), ref.std()
    with torch.no_grad():
        y = apply_model(m, ((x-mu)/sd)[None], device=dev, split=True, overlap=0.1)[0]
    v = (y[m.sources.index("vocals")]*sd+mu).mean(0).cpu().numpy().astype(np.float32)
    subprocess.run(["ffmpeg","-v","error","-y","-f","f32le","-ar","44100","-ac","1","-i","-","-ar","16000",str(out)],input=v.tobytes(),check=True)
    print(f.stem, flush=True)
