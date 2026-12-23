"""Fit one sequence classifier per trait and export its frozen CLS vectors."""

import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from mres.data import score_range
from mres.experiment import set_seed, write_json
from mres.metrics import qwk


def derive_target_seed(base_seed, label_name):
    digest = hashlib.sha256(label_name.encode("utf-8")).hexdigest()
    seed_offset = int(digest[:8], 16)
    return (int(base_seed) + seed_offset) % (2**32)


def build_base_encoder_forward_kwargs(model, inputs):
    """Recreate LongformerForSequenceClassification's global attention on CLS."""
    kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "return_dict": True,
    }
    if model.config.model_type == "longformer":
        global_attention_mask = torch.zeros_like(inputs["attention_mask"])
        global_attention_mask[:, 0] = 1
        kwargs["global_attention_mask"] = global_attention_mask
    return kwargs


def fit_trait(
    df, fold, trait, dataset, backbone, tokenizer, max_length, cfg, device, seed, path
):
    set_seed(derive_target_seed(seed, trait))
    bounds = score_range(dataset, trait)
    lo, hi = bounds
    labels = torch.tensor(df[trait].to_numpy() - lo)
    config = AutoConfig.from_pretrained(backbone, num_labels=hi - lo + 1)
    for name in (
        "hidden_dropout_prob",
        "attention_probs_dropout_prob",
        "classifier_dropout",
    ):
        if hasattr(config, name):
            setattr(config, name, cfg["dropout"])
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone, config=config, ignore_mismatched_sizes=True
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["encoder_lr"])
    texts = df.text.tolist()

    def batches(indices, shuffle=False):
        for idx in DataLoader(
            indices, batch_size=cfg["encoder_batch_size"], shuffle=shuffle
        ):
            tokens = tokenizer(
                [texts[i] for i in idx.tolist()],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            yield tokens.to(device), labels[idx].to(device)

    best = -float("inf")
    for epoch in range(1, cfg["encoder_epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated = seen = 0
        for step, (inputs, y) in enumerate(batches(fold.train, shuffle=True), 1):
            loss = model(**inputs, labels=y).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss for {trait}")
            # Average by examples, including an incomplete final accumulation window.
            (loss * len(y)).backward()
            accumulated += len(y)
            seen += len(y)
            if step % cfg["accumulation_steps"] == 0 or seen == len(fold.train):
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
        model.eval()
        with torch.no_grad():
            pred = torch.cat(
                [
                    model(**inputs).logits.argmax(1).cpu()
                    for inputs, _ in batches(fold.val)
                ]
            )
        score = qwk(df[trait].to_numpy()[fold.val], pred.numpy() + lo, bounds)
        rank = score if score is not None else -float("inf")
        if epoch == 1 or rank > best:
            best = rank
            selected = {"epoch": epoch, "val_qwk": score}
            torch.save(model.state_dict(), path)
        if epoch - selected["epoch"] >= cfg["patience"]:
            break

    del optimizer
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    vectors = []
    with torch.no_grad():
        for inputs, _ in batches(np.arange(len(df))):
            result = model.base_model(
                **build_base_encoder_forward_kwargs(model, inputs)
            )
            vectors.append(result.last_hidden_state[:, 0, :].cpu().float())
    return torch.cat(vectors), selected


def train_encoders(df, fold, traits, args, cfg, root):
    """Train the requested classifiers on one fold and return frozen vectors."""
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    if args.max_length > tokenizer.model_max_length:
        raise ValueError("Requested max length exceeds the tokenizer limit")
    vectors = {}
    selections = {}
    for trait in traits:
        print(f"Training trait encoder for {trait}", flush=True)
        vectors[trait], selections[trait] = fit_trait(
            df,
            fold,
            trait,
            args.dataset,
            args.backbone,
            tokenizer,
            args.max_length,
            cfg,
            args.device,
            cfg["encoder_seed"],
            root / f"{trait}.pt",
        )
    write_json(root / "encoders.json", selections)
    return vectors
