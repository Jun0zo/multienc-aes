"""Score-conditioned contrastive term from the experiment's CombinedLoss."""

import numpy as np
import torch
import torch.nn.functional as F


class ScorePrototypes:
    """Detached per-score means. Fit once per epoch on the training partition."""

    def __init__(self, embeddings, scores):
        self.means = {
            int(score): embeddings[scores == score].detach().mean(0)
            for score in scores.unique(sorted=True)
        }
        if len(self.means) < 2:
            raise ValueError(
                "Contrastive learning requires two distinct training scores"
            )
        self.others = {s: [k for k in self.means if k != s] for s in self.means}

    def loss(self, embeddings, labels, lambda1, lambda2):
        scores = labels.tolist()
        positive = torch.stack([self.means[s] for s in scores]).to(embeddings.device)
        negative = torch.stack(
            [self.means[int(np.random.choice(self.others[s]))] for s in scores]
        ).to(embeddings.device)
        dist_positive = F.pairwise_distance(embeddings, positive)
        dist_negative = F.pairwise_distance(embeddings, negative)
        p = dist_positive / (dist_positive + dist_negative + 1e-6)
        q = torch.abs(F.cosine_similarity(embeddings, negative, dim=1))
        return (p * lambda1 + q * lambda2).mean()
