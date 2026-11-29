"""Check the environment of the GPU PC: library versions, GPU, and a tiny XGBoost test.

Run from the repo root:   python -m pipeline.benchmark_m5.check_env
Input:   none
Output:  pipeline/datasets/favorita/results/env.json (also printed)

Never crashes: any failure is recorded in the JSON.
"""
import json
import os
import platform
import subprocess
import time
import numpy as np
import pandas as pd
from pipeline.benchmark_m5 import config

PACKAGES = ["pandas", "numpy", "pyarrow", "scikit-learn", "xgboost", "joblib", "matplotlib"]


def version(pkg):
    try:
        from importlib.metadata import version as v
        return v(pkg)
    except Exception as e:
        return f"not installed ({e})"


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def nvidia_smi():
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else f"error (exit {r.returncode}): {r.stderr.strip()}"
    except Exception as e:
        return f"error: {e}"


def xgb_test(device):
    try:
        import xgboost as xgb
        rng = np.random.default_rng(config.RANDOM_STATE)
        n = 20_000
        X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
        X["cat"] = pd.Categorical(rng.choice(list("abcde"), n))
        y = X["x0"] * 2 + X["x1"] + rng.normal(size=n)
        m = xgb.XGBRegressor(n_estimators=50, tree_method="hist", enable_categorical=True,
                             device=device, random_state=config.RANDOM_STATE)
        t = time.time()
        m.fit(X, y)
        fit_time = round(time.time() - t, 3)
        # XGBoost silently falls back to CPU when no GPU is visible; ask the booster what it really used
        used = json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
        if device == "cuda" and not used.startswith("cuda"):
            return {"ok": False, "error": f"asked for cuda, XGBoost used {used}", "fit_time_s": fit_time}
        return {"ok": True, "device_used": used, "fit_time_s": fit_time}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    info = {"python": platform.python_version(), "os": platform.platform(),
            "cpu": cpu_name(), "cpu_cores": os.cpu_count(),
            "packages": {p: version(p) for p in PACKAGES}, "nvidia_smi": nvidia_smi()}
    try:
        import xgboost
        info["xgboost_use_cuda"] = xgboost.build_info().get("USE_CUDA")
    except Exception as e:
        info["xgboost_use_cuda"] = f"error: {e}"
    info["xgboost_test"] = {"cuda": xgb_test("cuda"), "cpu": xgb_test("cpu")}

    text = json.dumps(info, indent=2)
    (config.OUT_DIR / "env.json").write_text(text)
    print(text)
