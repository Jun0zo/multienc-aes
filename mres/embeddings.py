"""Exchange frozen, fold-specific trait vectors between the two commands."""

import hashlib

import torch


def input_digest(csv, run):
    """Bind the vector rows to the exact input, encoder settings and split manifest."""
    digest = hashlib.sha256()
    for path in (csv, run / "run.json", run / "splits.csv"):
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def save_embeddings(root, fold, digest, vectors):
    torch.save(
        {"fold": fold, "input_digest": digest, "vectors": vectors},
        root / "embeddings.pt",
    )


def load_embeddings(root, fold, digest, traits, rows):
    path = root / f"fold-{fold}" / "embeddings.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["fold"] != fold or saved["input_digest"] != digest:
        raise ValueError(f"CSV, encoder settings or fold assignments differ for {path}")
    vectors = saved["vectors"]
    if set(vectors) != set(traits):
        raise ValueError(f"Expected embeddings for all rubric traits in {path}")
    widths = set()
    for trait, x in vectors.items():
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[0] != rows
            or not x.shape[1]
            or x.dtype != torch.float32
        ):
            raise ValueError(f"Invalid embedding shape or type for {trait} in {path}")
        widths.add(x.shape[1])
    if len(widths) != 1:
        raise ValueError(f"Inconsistent embedding dimensions in {path}")
    return vectors
