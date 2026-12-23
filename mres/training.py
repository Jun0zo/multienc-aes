"""Scorer training with fold-local prototypes and validation checkpoints."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import score_range
from .experiment import set_seed
from .loss import ScorePrototypes
from .metrics import qwk, report
from .model import EssayScorer


def train_scorer(
    df, fold, vectors, groups, dataset, target, stage, cfg, device, seed, root
):
    set_seed(seed)
    bounds = score_range(dataset, target)
    lo, hi = bounds
    gold = df[target].to_numpy()
    labels = torch.tensor(gold - lo)
    dim = next(iter(vectors.values())).size(1)
    model = EssayScorer(
        dim, cfg["hidden_sizes"], hi - lo + 1, groups, cfg["dropout"], stage, target
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["scorer_lr"])
    batch = cfg["scorer_batch_size"]
    checkpoint = root / "scorer.pt"

    def forward(index):
        return model({name: x[index].to(device) for name, x in vectors.items()})

    @torch.no_grad()
    def prototypes():
        model.eval()
        train_z = torch.cat(
            [forward(index)[1].cpu() for index in DataLoader(fold.train, batch)]
        )
        return ScorePrototypes(train_z, labels[fold.train])

    @torch.no_grad()
    def predict(indices):
        model.eval()
        return np.concatenate(
            [
                forward(idx)[0].argmax(1).cpu().numpy() + lo
                for idx in DataLoader(indices, batch)
            ]
        )

    best = -float("inf")
    history = []
    for epoch in range(1, cfg["scorer_epochs"] + 1):
        bank = prototypes() if stage == "m4" else None
        model.train()
        running = 0.0
        for idx in DataLoader(fold.train, batch, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits, z = forward(idx)
            y = labels[idx].to(device)
            loss = F.cross_entropy(logits, y)
            if bank is not None:
                cl = bank.loss(z, y, cfg["lambda1"], cfg["lambda2"])
                weight = cfg["contrastive_weight"]
                loss = (1 - weight) * loss + weight * cl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            running += loss.item() * len(idx)
        score = qwk(gold[fold.val], predict(fold.val), bounds)
        history.append(
            {"epoch": epoch, "train_loss": running / len(fold.train), "val_qwk": score}
        )
        rank = score if score is not None else -float("inf")
        if epoch == 1 or rank > best:
            best = rank
            selected = history[-1]
            torch.save(model.state_dict(), checkpoint)
        if epoch - selected["epoch"] >= cfg["patience"]:
            break

    pd.DataFrame(history).to_csv(root / "history.csv", index=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    pred = predict(fold.test)
    categories = df.category.to_numpy()[fold.test] if dataset == "aihub" else None
    pd.DataFrame(
        {"ID": df.ID.iloc[fold.test], "gold": gold[fold.test], "predicted": pred}
    ).to_csv(root / "test.csv", index=False)
    return {
        "selection": selected,
        "test": report(gold[fold.test], pred, bounds, categories),
    }
