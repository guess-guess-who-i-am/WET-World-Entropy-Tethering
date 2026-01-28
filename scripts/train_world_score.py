import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Ensure project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.world_score import ScoreCheckpoint, ScoreNet, save_score_checkpoint


def load_hidden(path: Path) -> Dict:
    return torch.load(path, map_location="cpu")


def prepare_states(obj: Dict, pos_key: str, label_key: str) -> Tuple[np.ndarray, np.ndarray]:
    states = obj["states"][pos_key].float().numpy()
    labels = np.array([m.get(label_key, m.get("world_label")) for m in obj["meta"]])
    return states, labels


def stratified_split(labels: np.ndarray, train_ratio: float = 0.8, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    uniq = np.unique(labels)
    for lab in uniq:
        idxs = np.where(labels == lab)[0]
        rng.shuffle(idxs)
        if len(idxs) == 1:
            train_idx.extend(idxs)
            continue
        n_train = max(1, int(np.floor(train_ratio * len(idxs))))
        n_train = min(n_train, len(idxs) - 1)
        train_idx.extend(idxs[:n_train])
        val_idx.extend(idxs[n_train:])
    return np.array(train_idx, dtype=int), np.array(val_idx, dtype=int)


def train_probe(X: np.ndarray, y: np.ndarray):
    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(max_iter=1000, multi_class="auto", n_jobs=1),
    )
    clf.fit(X, y)
    return clf


def select_best_layer(states: np.ndarray, labels: np.ndarray, seed: int = 42) -> int:
    train_idx, val_idx = stratified_split(labels, train_ratio=0.8, seed=seed)
    n_layers = states.shape[1]
    best_layer = 0
    best_acc = -1.0
    for layer in range(n_layers):
        clf = train_probe(states[train_idx, layer, :], labels[train_idx])
        acc = clf.score(states[val_idx, layer, :], labels[val_idx]) if val_idx.size > 0 else clf.score(
            states[train_idx, layer, :], labels[train_idx]
        )
        if acc > best_acc:
            best_acc = acc
            best_layer = layer
    return best_layer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden_path", type=Path, required=True)
    parser.add_argument("--pos", default="Pques")
    parser.add_argument("--label_key", default="world_label")
    parser.add_argument("--layer", type=int, default=None, help="Layer index; default selects best probe layer")
    parser.add_argument("--out_dir", type=Path, default=Path("data/score_models"))
    parser.add_argument("--sigma_min", type=float, default=0.01)
    parser.add_argument("--sigma_max", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--time_dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    obj = load_hidden(args.hidden_path)
    if args.pos not in obj["states"]:
        raise KeyError(f"Position {args.pos} not in {args.hidden_path}")
    X_all, y_all = prepare_states(obj, args.pos, args.label_key)
    if args.layer is None:
        args.layer = select_best_layer(X_all, y_all, seed=args.seed)
    X = X_all[:, args.layer, :]
    labels = y_all

    uniq = sorted({str(l) for l in labels})
    world_to_idx = {w: i for i, w in enumerate(uniq)}
    y_idx = np.array([world_to_idx[str(l)] for l in labels], dtype=np.int64)

    mean = torch.tensor(X.mean(axis=0), dtype=torch.float32)
    scale = torch.tensor(X.std(axis=0) + 1e-6, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScoreNet(
        dim=X.shape[1],
        num_worlds=len(world_to_idx),
        hidden_dim=args.hidden_dim,
        time_dim=args.time_dim,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_idx, dtype=torch.int64, device=device)

    def sample_sigma(batch: int) -> torch.Tensor:
        # Log-uniform noise scale (VE-SDE style), standard in denoising score matching.
        t = torch.rand((batch, 1), device=device)
        sigma = args.sigma_min * (args.sigma_max / args.sigma_min) ** t
        return t, sigma

    num_samples = X_t.shape[0]
    for _ in range(args.epochs):
        idx = rng.permutation(num_samples)
        for start in range(0, num_samples, args.batch_size):
            batch = idx[start : start + args.batch_size]
            h = X_t[batch]
            w = y_t[batch]
            t, sigma = sample_sigma(h.size(0))
            eps = torch.randn_like(h)
            h_noisy = h + sigma * eps
            h_norm = (h_noisy - mean.to(device)) / scale.to(device)
            pred_eps = model(h_norm, t, w)
            loss = torch.mean((pred_eps - eps) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ScoreCheckpoint(
        state_dict=model.state_dict(),
        dim=X.shape[1],
        hidden_dim=args.hidden_dim,
        time_dim=args.time_dim,
        layer=int(args.layer),
        pos=args.pos,
        label_key=args.label_key,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        mean=mean,
        scale=scale,
        world_to_idx=world_to_idx,
    )
    out_path = args.out_dir / "score_model.pt"
    save_score_checkpoint(out_path, model, ckpt)
    print(f"Saved score model -> {out_path}")


if __name__ == "__main__":
    main()
