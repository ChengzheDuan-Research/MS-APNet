import json
import os
import subprocess
import urllib.request

print("=== 1. PyTorch / CUDA Check ===")
try:
    import torch
    print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        x = torch.randn(4, 4, device="cuda")
        print("CUDA matmul ok:", float((x @ x).sum().item()))
except Exception as e:
    print("CUDA test error:", e)

print("\n=== 2. Installed Packages ===")
for pkg in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn", "xgboost", "lightgbm", "shap", "gdown"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception:
        print(f"  {pkg}: NOT INSTALLED")

print("\n=== 3. HuggingFace Datasets Search ===")
def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))

for q in ["DEAM", "PMEmo", "EMOPIA", "music-emotion"]:
    try:
        data = fetch_json(f"https://huggingface.co/api/datasets?search={q}&limit=10")
        print(f"HF [{q}]:", [(d.get("id"), d.get("downloads")) for d in data])
    except Exception as e:
        print(f"HF [{q}] err:", e)

print("\n=== 4. GitHub Search for DEAM / PMEmo data repos ===")
for q in ["PMEmo+static_annotations", "DEAM+annotations+features"]:
    try:
        data = fetch_json(f"https://api.github.com/search/repositories?q={q}&per_page=8")
        print(f"GH [{q}]:", [(r["full_name"], r["size"], r["stargazers_count"]) for r in data.get("items", [])])
    except Exception as e:
        print(f"GH [{q}] err:", e)
