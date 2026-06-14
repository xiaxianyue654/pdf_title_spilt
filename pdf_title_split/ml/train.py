from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .dataset import LabeledTitleSample, load_labeled_samples, split_samples
from .model import FEATURE_DIM, MAX_LEVEL, PATTERN_VOCAB, compute_normalizer, require_training_dependencies


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the optional title classifier.")
    parser.add_argument("--train-data", required=True, help="Path to labeled JSONL training data.")
    parser.add_argument("--output-dir", required=True, help="Directory to store the trained model.")
    parser.add_argument("--base-model", default="hfl/chinese-roberta-wwm-ext", help="Base HuggingFace model name.")
    parser.add_argument("--epochs", type=int, default=4, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max sequence length.")
    parser.add_argument("--device", default="cuda", help="Training device, e.g. cuda or cpu.")
    parser.add_argument("--heading-loss-weight", type=float, default=1.0, help="Loss weight for heading classification.")
    parser.add_argument("--level-loss-weight", type=float, default=0.8, help="Loss weight for level classification.")
    parser.add_argument("--feature-hidden-dim", type=int, default=128, help="Fusion hidden dimension.")
    parser.add_argument("--pattern-embedding-dim", type=int, default=8, help="Pattern embedding dimension.")
    parser.add_argument("--raw-level-embedding-dim", type=int, default=4, help="Raw level embedding dimension.")
    args = parser.parse_args()

    torch, _transformers = require_training_dependencies()
    transformers = _transformers

    samples = load_labeled_samples(args.train_data)
    if len(samples) < 2:
        raise SystemExit("Need at least 2 labeled samples to train.")

    train_samples, val_samples = split_samples(samples, train_ratio=args.train_ratio, seed=args.seed, shuffle=True)
    if not val_samples:
        raise SystemExit("Validation split is empty. Increase the dataset size or lower --train-ratio.")

    device = _resolve_training_device(torch, args.device)
    _set_seed(torch, args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.base_model)
    encoder = transformers.AutoModel.from_pretrained(args.base_model)
    normalizer = compute_normalizer(train_samples)

    train_dataset = _TitleTrainingDataset(train_samples, tokenizer, normalizer, torch, args.max_length)
    val_dataset = _TitleTrainingDataset(val_samples, tokenizer, normalizer, torch, args.max_length)

    encoder.to(device)
    encoder.train()
    head = _MultiTaskClassifierHead(
        torch=torch,
        hidden_size=int(getattr(encoder.config, "hidden_size")),
        feature_hidden_dim=args.feature_hidden_dim,
        pattern_embedding_dim=args.pattern_embedding_dim,
        raw_level_embedding_dim=args.raw_level_embedding_dim,
    )
    head.to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    heading_loss_fn = torch.nn.BCEWithLogitsLoss()
    level_loss_fn = torch.nn.CrossEntropyLoss()

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    best_state: dict[str, Any] | None = None
    best_metric = float("-inf")
    best_summary: dict[str, float] | None = None

    for _epoch in range(args.epochs):
        encoder.train()
        head.train()
        for batch in train_loader:
            optimizer.zero_grad()
            batch = _move_batch_to_device(batch, device)
            outputs = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            pooled = outputs.last_hidden_state[:, 0, :]
            heading_logits, level_logits = head(
                pooled,
                batch["numeric_features"],
                batch["pattern_id"],
                batch["raw_level_id"],
            )
            heading_loss = heading_loss_fn(heading_logits.squeeze(-1), batch["label_is_heading"])
            level_loss = level_loss_fn(level_logits, batch["label_level"])
            loss = args.heading_loss_weight * heading_loss + args.level_loss_weight * level_loss
            loss.backward()
            optimizer.step()

        summary = _evaluate(encoder, head, val_loader, device, torch)
        score = summary["heading_precision"] * 0.7 + summary["level_accuracy"] * 0.3
        if score > best_metric:
            best_metric = score
            best_summary = summary
            best_state = {
                "encoder": _clone_state_dict(encoder.state_dict()),
                "head": _clone_nested_state_dict(head.state_dict()),
            }

    if best_state is None or best_summary is None:
        raise SystemExit("Training finished without producing a valid checkpoint.")

    encoder.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    encoder.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    torch.save(head.export_state(), output_dir / "classifier_head.pt")

    metadata = {
        "backend": "transformers",
        "base_model": args.base_model,
        "device": "cpu",
        "max_length": args.max_length,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "feature_dim": FEATURE_DIM,
        "feature_normalizer": normalizer.to_dict(),
        "pattern_embedding_dim": args.pattern_embedding_dim,
        "raw_level_embedding_dim": args.raw_level_embedding_dim,
        "feature_hidden_dim": args.feature_hidden_dim,
        "metrics": best_summary,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "metrics": best_summary}, ensure_ascii=False, indent=2))
    return 0


class _TitleTrainingDataset:
    def __init__(self, samples: list[LabeledTitleSample], tokenizer: Any, normalizer: Any, torch: Any, max_length: int) -> None:
        self._samples = samples
        self._tokenizer = tokenizer
        self._normalizer = normalizer
        self._torch = torch
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from .model import MAX_LEVEL, build_feature_vector, build_pattern_id

        sample = self._samples[index]
        encoded = self._tokenizer(
            sample.features.text,
            truncation=True,
            padding="max_length",
            max_length=self._max_length,
            return_tensors="pt",
        )
        numeric = self._normalizer.normalize(build_feature_vector(sample.features))
        raw_level = max(0, min(sample.features.raw_level_from_regex, MAX_LEVEL))
        label_level = max(0, min(sample.label_level, MAX_LEVEL))
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "numeric_features": self._torch.tensor(numeric, dtype=self._torch.float32),
            "pattern_id": self._torch.tensor(build_pattern_id(sample.features.pattern), dtype=self._torch.long),
            "raw_level_id": self._torch.tensor(raw_level, dtype=self._torch.long),
            "label_is_heading": self._torch.tensor(1.0 if sample.label_is_heading else 0.0, dtype=self._torch.float32),
            "label_level": self._torch.tensor(label_level, dtype=self._torch.long),
        }


class _MultiTaskClassifierHead:
    def __init__(
        self,
        *,
        torch: Any,
        hidden_size: int,
        feature_hidden_dim: int,
        pattern_embedding_dim: int,
        raw_level_embedding_dim: int,
    ) -> None:
        self._torch = torch
        self._nn = torch.nn
        self.pattern_embedding = self._nn.Embedding(len(PATTERN_VOCAB), pattern_embedding_dim)
        self.raw_level_embedding = self._nn.Embedding(MAX_LEVEL + 1, raw_level_embedding_dim)
        fusion_input_dim = hidden_size + FEATURE_DIM + pattern_embedding_dim + raw_level_embedding_dim
        self.fusion = self._nn.Linear(fusion_input_dim, feature_hidden_dim)
        self.heading = self._nn.Linear(feature_hidden_dim, 1)
        self.level = self._nn.Linear(feature_hidden_dim, MAX_LEVEL + 1)

    def parameters(self) -> Any:
        params = []
        params.extend(self.pattern_embedding.parameters())
        params.extend(self.raw_level_embedding.parameters())
        params.extend(self.fusion.parameters())
        params.extend(self.heading.parameters())
        params.extend(self.level.parameters())
        return params

    def to(self, device: str) -> "_MultiTaskClassifierHead":
        self.pattern_embedding.to(device)
        self.raw_level_embedding.to(device)
        self.fusion.to(device)
        self.heading.to(device)
        self.level.to(device)
        return self

    def train(self) -> None:
        self.pattern_embedding.train()
        self.raw_level_embedding.train()
        self.fusion.train()
        self.heading.train()
        self.level.train()

    def eval(self) -> None:
        self.pattern_embedding.eval()
        self.raw_level_embedding.eval()
        self.fusion.eval()
        self.heading.eval()
        self.level.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "pattern_embedding": self.pattern_embedding.state_dict(),
            "raw_level_embedding": self.raw_level_embedding.state_dict(),
            "fusion": self.fusion.state_dict(),
            "heading": self.heading.state_dict(),
            "level": self.level.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pattern_embedding.load_state_dict(state["pattern_embedding"])
        self.raw_level_embedding.load_state_dict(state["raw_level_embedding"])
        self.fusion.load_state_dict(state["fusion"])
        self.heading.load_state_dict(state["heading"])
        self.level.load_state_dict(state["level"])

    def export_state(self) -> dict[str, Any]:
        return {
            "pattern_embedding": self.pattern_embedding.weight.detach().cpu(),
            "raw_level_embedding": self.raw_level_embedding.weight.detach().cpu(),
            "fusion_weight": self.fusion.weight.detach().cpu().transpose(0, 1),
            "fusion_bias": self.fusion.bias.detach().cpu(),
            "heading_weight": self.heading.weight.detach().cpu().transpose(0, 1),
            "heading_bias": self.heading.bias.detach().cpu(),
            "level_weight": self.level.weight.detach().cpu().transpose(0, 1),
            "level_bias": self.level.bias.detach().cpu(),
        }

    def __call__(self, pooled: Any, numeric_features: Any, pattern_id: Any, raw_level_id: Any) -> tuple[Any, Any]:
        pattern_embed = self.pattern_embedding(pattern_id)
        raw_level_embed = self.raw_level_embedding(raw_level_id)
        combined = self._torch.cat([pooled, numeric_features, pattern_embed, raw_level_embed], dim=-1)
        hidden = self._torch.relu(self.fusion(combined))
        return self.heading(hidden), self.level(hidden)


def _evaluate(encoder: Any, head: Any, data_loader: Any, device: str, torch: Any) -> dict[str, float]:
    encoder.eval()
    head.eval()
    heading_tp = 0
    heading_fp = 0
    heading_fn = 0
    level_correct = 0
    total = 0

    with torch.no_grad():
        for batch in data_loader:
            batch = _move_batch_to_device(batch, device)
            outputs = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            pooled = outputs.last_hidden_state[:, 0, :]
            heading_logits, level_logits = head(
                pooled,
                batch["numeric_features"],
                batch["pattern_id"],
                batch["raw_level_id"],
            )
            heading_preds = (torch.sigmoid(heading_logits.squeeze(-1)) >= 0.5).long()
            level_preds = torch.argmax(level_logits, dim=-1)

            heading_labels = batch["label_is_heading"].long()
            level_labels = batch["label_level"]

            heading_tp += int(((heading_preds == 1) & (heading_labels == 1)).sum().item())
            heading_fp += int(((heading_preds == 1) & (heading_labels == 0)).sum().item())
            heading_fn += int(((heading_preds == 0) & (heading_labels == 1)).sum().item())
            level_correct += int((level_preds == level_labels).sum().item())
            total += int(level_labels.shape[0])

    precision = heading_tp / max(heading_tp + heading_fp, 1)
    recall = heading_tp / max(heading_tp + heading_fn, 1)
    level_accuracy = level_correct / max(total, 1)
    return {
        "heading_precision": round(precision, 4),
        "heading_recall": round(recall, 4),
        "level_accuracy": round(level_accuracy, 4),
    }


def _move_batch_to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {key: value.to(device) for key, value in batch.items()}


def _resolve_training_device(torch: Any, requested_device: str) -> str:
    normalized = requested_device.strip().lower()
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available. Use --device cpu or install a GPU-enabled PyTorch build.")
        return requested_device
    return requested_device


def _set_seed(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clone_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def _clone_nested_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    cloned: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            cloned[key] = _clone_state_dict(value)
        else:
            cloned[key] = value
    return cloned


if __name__ == "__main__":
    raise SystemExit(main())
