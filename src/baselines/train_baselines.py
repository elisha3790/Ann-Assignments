"""Train all 4 baselines under identical conditions and store the best weights.

Run:  python -m src.baselines.train_baselines

Same splits, same loss (BCE with class weighting), same optimiser, same early stopping
(validation PR-AUC), best-checkpoint saving. Writes:
  saved_models/baselines/baseline_<k>_<name>_best.pt
  saved_models/weights_manifest.json
  experiments/history_<name>.json   (learning curves)
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.models import build_model
from src.data_pipeline import load_splits
from src.metrics import count_params_m, predict_proba
from src.utils import ensure_dir, load_config, save_json, set_seed


def pos_weight_value(y: np.ndarray, mode: str) -> float:
    ratio = (len(y) - y.sum()) / max(y.sum(), 1)
    return {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "full": float(ratio)}[mode]


@torch.no_grad()
def val_loss_fn(model, X, y, criterion, device):
    model.eval()
    xb, yb = torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)
    return criterion(model(xb).squeeze(-1), yb).item()


def train_one(name, k, data, cfg, device):
    tc = cfg["train"]
    set_seed(cfg["seed"])
    input_dim = data["X_train"].shape[1]
    model = build_model(name, input_dim).to(device)

    pw = pos_weight_value(data["y_train"], tc["pos_weight_mode"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    g = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(data["X_train"]), torch.from_numpy(data["y_train"])),
        batch_size=tc["batch_size"], shuffle=True, drop_last=True, generator=g,
    )

    best_ap, best_state, best_epoch, bad = -1.0, None, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": []}
    for epoch in range(1, tc["max_epochs"] + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            if name == "tabnet":
                loss = loss + tc["tabnet_lambda_sparse"] * (-model.last_m_loss)  # sparsity regulariser
            loss.backward()
            opt.step()
            running += loss.item()
        tr_loss = running / len(loader)

        vp = predict_proba(model, data["X_val"], device)
        v_ap = average_precision_score(data["y_val"], vp)
        v_loss = val_loss_fn(model, data["X_val"], data["y_val"], criterion, device)
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(v_loss); hist["val_pr_auc"].append(v_ap)
        print(f"[{name}] epoch {epoch:02d} train_loss={tr_loss:.4f} val_loss={v_loss:.4f} val_PR-AUC={v_ap:.4f}")

        if v_ap > best_ap:
            best_ap, best_epoch, bad = v_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())     # best-checkpoint callback
        else:
            bad += 1
            if bad >= tc["patience"]:
                print(f"[{name}] early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    fname = f"baseline_{k}_{name}_best.pt"
    path = os.path.join(cfg["paths"]["baselines_dir"], fname)
    torch.save(best_state, path)
    save_json(hist, os.path.join(cfg["paths"]["experiments_dir"], f"history_{name}.json"))
    model.load_state_dict(best_state)
    return {
        "filename": fname, "model_name": name, "framework": "pytorch",
        "input_dim": input_dim,
        "params": int(sum(p.numel() for p in model.parameters())),
        "params_million": round(count_params_m(model), 4),
        "size_mb": round(os.path.getsize(path) / 1e6, 4),
        "best_val_epoch": best_epoch, "epochs_run": len(hist["train_loss"]),
        "best_val_pr_auc": round(best_ap, 6),
    }


def main():
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device = {device}")
    ensure_dir(cfg["paths"]["baselines_dir"]); ensure_dir(cfg["paths"]["experiments_dir"])
    data = load_splits(cfg)
    entries = [train_one(n, k, data, cfg, device) for k, n in enumerate(cfg["train"]["models"], start=1)]
    save_json({"seed": cfg["seed"], "split_strategy": cfg["data"]["split_strategy"], "models": entries},
              cfg["paths"]["manifest"])
    print(f"[train] manifest written -> {cfg['paths']['manifest']}")


if __name__ == "__main__":
    main()
