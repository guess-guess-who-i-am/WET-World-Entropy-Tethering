import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_hidden(path: Path) -> Dict:
    return torch.load(path, map_location="cpu")


def prepare_states(obj: Dict, pos_key: str, label_key: str = "world_label") -> Tuple[np.ndarray, np.ndarray]:
    states = obj["states"][pos_key].float().numpy()
    labels = np.array([m.get(label_key, m.get("world_label")) for m in obj["meta"]])
    return states, labels


def stratified_split(labels: np.ndarray, train_ratio: float = 0.8, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    uniq = np.unique(labels)
    for lab in uniq:
        idxs = np.where(labels == lab)[0]
        rng.shuffle(idxs)
        if len(idxs) == 1:
            train_idx.extend(idxs)
            continue
        n_train = max(1, int(np.floor(train_ratio * len(idxs))))
        n_train = min(n_train, len(idxs) - 1)  # ensure at least one test if possible
        train_idx.extend(idxs[:n_train])
        test_idx.extend(idxs[n_train:])
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def slice_obj(obj: Dict, pos: str, indices: np.ndarray) -> Dict:
    if indices.size == 0:
        return {}
    return {
        "states": {pos: obj["states"][pos][indices]},
        "meta": [obj["meta"][int(i)] for i in indices],
    }


def train_probe(X: np.ndarray, y: np.ndarray):
    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(
            max_iter=1000,
            multi_class="auto",
            n_jobs=1,
        ),
    )
    clf.fit(X, y)
    return clf


def build_probe_payload(
    clf,
    best_layer: int,
    pos: str,
    label_key: str,
    dataset: str,
    train_cond: str,
    entropy_tau: float,
    entropy_percentile: float,
    best_acc: float,
) -> Dict:
    scaler = clf.named_steps["standardscaler"]
    lr = clf.named_steps["logisticregression"]
    W = lr.coef_.astype(np.float32)
    b = lr.intercept_.astype(np.float32)
    classes = lr.classes_
    if W.shape[0] == 1 and len(classes) == 2:
        W = np.vstack([np.zeros_like(W[0]), W[0]])
        b = np.array([0.0, b[0]], dtype=np.float32)
    payload = {
        "W": torch.tensor(W, dtype=torch.float32),
        "b": torch.tensor(b, dtype=torch.float32),
        "classes": [str(c) for c in classes],
        "mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "layer": int(best_layer),
        "pos": pos,
        "label_key": label_key,
        "dataset": dataset,
        "train_cond": train_cond,
        "entropy_tau": float(entropy_tau),
        "entropy_percentile": float(entropy_percentile),
        "best_val_acc": float(best_acc),
    }
    return payload


def train_and_save_probe(
    dataset: str,
    hidden_dir: Path,
    pos: str,
    label_key: str,
    train_cond: str,
    train_ratio: float,
    seed: int,
    entropy_percentile: float,
    out_dir: Path,
    all_layers: bool = False,
):
    path = hidden_dir / f"{dataset}_{train_cond}_hidden.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    obj = load_hidden(path)
    if pos not in obj["states"]:
        raise KeyError(f"Position {pos} not found in {path}")
    X, y = prepare_states(obj, pos, label_key)
    train_idx, val_idx = stratified_split(y, train_ratio=train_ratio, seed=seed)
    n_layers = X.shape[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    if all_layers:
        eval_idx = val_idx if val_idx.size > 0 else train_idx
        for layer in range(n_layers):
            clf = train_probe(X[train_idx, layer, :], y[train_idx])
            acc = clf.score(X[eval_idx, layer, :], y[eval_idx])
            probs = clf.predict_proba(X[eval_idx, layer, :])
            probs = np.clip(probs, 1e-8, 1.0)
            p_hat = probs.max(axis=1)
            p_hat = np.clip(p_hat, 1e-8, 1.0 - 1e-8)
            entropy = -(p_hat * np.log(p_hat) + (1.0 - p_hat) * np.log(1.0 - p_hat))
            entropy_tau = float(np.percentile(entropy, entropy_percentile))
            payload = build_probe_payload(
                clf,
                layer,
                pos,
                label_key,
                dataset,
                train_cond,
                entropy_tau,
                entropy_percentile,
                acc,
            )
            out_path = out_dir / f"{dataset}_{train_cond}_{pos}_{label_key}_layer{layer}.pt"
            torch.save(payload, out_path)
        print(f"Saved probes for all {n_layers} layers -> {out_dir}")
        return
    best_layer = 0
    best_acc = -1.0
    for layer in range(n_layers):
        clf = train_probe(X[train_idx, layer, :], y[train_idx])
        acc = clf.score(X[val_idx, layer, :], y[val_idx]) if val_idx.size > 0 else clf.score(
            X[train_idx, layer, :], y[train_idx]
        )
        if acc > best_acc:
            best_acc = acc
            best_layer = layer
    clf = train_probe(X[train_idx, best_layer, :], y[train_idx])
    eval_idx = val_idx if val_idx.size > 0 else train_idx
    probs = clf.predict_proba(X[eval_idx, best_layer, :])
    probs = np.clip(probs, 1e-8, 1.0)
    p_hat = probs.max(axis=1)
    p_hat = np.clip(p_hat, 1e-8, 1.0 - 1e-8)
    entropy = -(p_hat * np.log(p_hat) + (1.0 - p_hat) * np.log(1.0 - p_hat))
    entropy_tau = float(np.percentile(entropy, entropy_percentile))
    payload = build_probe_payload(
        clf,
        best_layer,
        pos,
        label_key,
        dataset,
        train_cond,
        entropy_tau,
        entropy_percentile,
        best_acc,
    )
    out_path = out_dir / f"{dataset}_{train_cond}_{pos}_{label_key}_layer{best_layer}.pt"
    torch.save(payload, out_path)
    print(f"Saved probe -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="timechara")
    parser.add_argument("--hidden_dir", type=Path, default=Path("data/hidden_states"))
    parser.add_argument("--save_probe", action="store_true", help="Save best linear probe for steering")
    parser.add_argument("--probe_pos", default="Pques")
    parser.add_argument("--probe_label_key", default="world_spec")
    parser.add_argument("--probe_train_cond", default="SWC")
    parser.add_argument("--probe_train_ratio", type=float, default=0.8)
    parser.add_argument("--probe_seed", type=int, default=42)
    parser.add_argument("--probe_entropy_percentile", type=float, default=95.0)
    parser.add_argument("--probe_out_dir", type=Path, default=Path("data/probes"))
    parser.add_argument("--probe_all_layers", action="store_true",
                        help="Save a probe for every layer instead of only the best one")
    args = parser.parse_args()

    if args.save_probe:
        datasets = ["timechara", "neoqa","triviaqa"] if args.dataset == "both" else [args.dataset]
        for ds in datasets:
            train_and_save_probe(
                ds,
                args.hidden_dir,
                args.probe_pos,
                args.probe_label_key,
                args.probe_train_cond,
                args.probe_train_ratio,
                args.probe_seed,
                args.probe_entropy_percentile,
                args.probe_out_dir,
                all_layers=args.probe_all_layers,
            )


if __name__ == "__main__":
    main()
