"""5-minute live-verification helper: reload every saved checkpoint and check it works.

Run:  python -m src.verify_weights
"""
import os

import numpy as np
import torch

from src.baselines.models import build_model
from src.data_pipeline import load_splits
from src.metrics import predict_proba
from src.utils import load_config, load_json


def main():
    cfg = load_config()
    manifest = load_json(cfg["paths"]["manifest"])
    z = load_splits(cfg)
    X, y = z["X_test"][:2000], z["y_test"][:2000]
    for e in manifest["models"]:
        path = os.path.join(cfg["paths"]["baselines_dir"], e["filename"])
        model = build_model(e["model_name"], e["input_dim"])
        model.load_state_dict(torch.load(path, map_location="cpu"))      # strict load = clean reload
        p = predict_proba(model, X)
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        n_params = sum(t.numel() for t in model.parameters())
        assert n_params == e["params"], "parameter count differs from manifest"
        print(f"OK  {e['filename']:<34} params={n_params:>9,}  size={os.path.getsize(path)/1e6:.3f} MB  "
              f"best_val_epoch={e['best_val_epoch']}  mean_prob_on_frauds={p[y == 1].mean() if y.sum() else float('nan'):.3f}")
    print("All checkpoints reloaded cleanly.")


if __name__ == "__main__":
    main()
