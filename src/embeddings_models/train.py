"""Train one config, evaluate on the test split and save the run.

    PYTHONPATH=src python -m embeddings_models.train configs/v1.json

Each run gets its own folder, data/embeddings_exploration/runs/<name>-<time>/:
    config.json    the full config used (defaults filled in)
    metrics.json   test metrics
    model.pt       weights (including the lattice normalisation)
    embeddings.npz jid, split and z for every crystal
and one row is appended to data/embeddings_exploration/results.csv.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

from embeddings_models.features import featurize
from embeddings_models.model import SiteSetModel
from embeddings_models.paths import DATASET_DIR, OUTPUT_DIR, RUNS_DIR

DEFAULTS = {
    "name": "v1",
    "dataset": "v1",                     # data/embeddings_exploration/dataset/<dataset>.csv
    "target": "bandgap_optb88vdw",       # or bandgap_mbj (fewer crystals)
    "site_dim": 32,
    "sg_dim": 16,
    "hidden": 64,
    "z_dim": 16,
    "use_letter": True,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 300,
    "patience": 20,                      # stop after this many epochs without val improvement
    "seed": 0,
}
MODEL_KEYS = ("site_dim", "sg_dim", "hidden", "z_dim", "use_letter")


def _to_tensors(features, idx=slice(None)):
    return {key: torch.as_tensor(arr[idx]) for key, arr in features.items()}


@torch.no_grad()
def _predict(model, features):
    model.eval()
    batch = _to_tensors(features)
    return model(batch).numpy(), model.embed(batch).numpy()


def _metrics(y_true, y_pred):
    nonmetal = y_true > 0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mae_metals": float(mean_absolute_error(y_true[~nonmetal], y_pred[~nonmetal])),
        "mae_nonmetals": float(mean_absolute_error(y_true[nonmetal], y_pred[nonmetal])),
    }


def train(config):
    config = {**DEFAULTS, **config}
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])

    df = pd.read_csv(DATASET_DIR / f"{config['dataset']}.csv")
    df = df[df[config["target"]].notna()].reset_index(drop=True)
    features = featurize(df["dsl"])
    y = df[config["target"]].to_numpy(dtype=np.float32)
    idx = {split: np.flatnonzero(df["split"] == split) for split in ("train", "val", "test")}

    lattice_train = features["lattice"][idx["train"]]
    model = SiteSetModel(lattice_train.mean(0), lattice_train.std(0) + 1e-6,
                         **{k: config[k] for k in MODEL_KEYS})
    optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    y_t = torch.as_tensor(y)
    val_features = {k: v[idx["val"]] for k, v in features.items()}

    best_val, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(config["max_epochs"]):
        model.train()
        order = rng.permutation(idx["train"])
        for start in range(0, len(order), config["batch_size"]):
            b = order[start:start + config["batch_size"]]
            loss = torch.nn.functional.l1_loss(model(_to_tensors(features, b)), y_t[b])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        val_mae = mean_absolute_error(y[idx["val"]], _predict(model, val_features)[0])
        if val_mae < best_val:
            best_val, best_epoch = val_mae, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
        if epoch % 10 == 0:
            print(f"epoch {epoch:3d}  train loss {loss.item():.3f}  val MAE {val_mae:.3f}")
    model.load_state_dict(best_state)

    pred, z = _predict(model, features)
    test, train_idx = idx["test"], idx["train"]
    probe = Ridge().fit(z[train_idx], y[train_idx])
    metrics = {
        **_metrics(y[test], pred[test]),
        "baseline_mae": float(mean_absolute_error(y[test], np.full(len(test), np.median(y[train_idx])))),
        "ridge_probe_mae": float(mean_absolute_error(y[test], probe.predict(z[test]))),
        "val_mae": float(best_val),
        "best_epoch": best_epoch,
        "n_train": len(train_idx), "n_val": len(idx["val"]), "n_test": len(test),
        "n_params": sum(p.numel() for p in model.parameters()),
    }

    run_dir = RUNS_DIR / f"{config['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save(model.state_dict(), run_dir / "model.pt")
    np.savez(run_dir / "embeddings.npz", jid=df["jid"].to_numpy(), split=df["split"].to_numpy(), z=z)

    results = OUTPUT_DIR / "results.csv"
    pd.DataFrame([{"run": run_dir.name, **config, **metrics}]).to_csv(
        results, mode="a", header=not results.exists(), index=False
    )
    print(json.dumps(metrics, indent=2))
    print(f"saved to {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="JSON file; keys not given use DEFAULTS")
    args = parser.parse_args()
    with open(args.config) as f:
        train(json.load(f))


if __name__ == "__main__":
    main()
