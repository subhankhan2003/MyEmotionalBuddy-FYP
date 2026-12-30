from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def validate_text_model(model) -> None:
    """Reject a checkpoint whose DistilBERT head cannot depend on input text."""
    pre_classifier = getattr(model, "pre_classifier", None)
    weights = getattr(pre_classifier, "weight", None)
    if not isinstance(weights, torch.Tensor):
        raise ValueError("Text checkpoint is missing DistilBERT pre-classifier weights.")
    if not torch.isfinite(weights).all().item():
        raise ValueError("Text checkpoint has non-finite pre-classifier weights.")
    if torch.count_nonzero(weights).item() == 0:
        raise ValueError(
            "Text checkpoint has all-zero pre_classifier weights and cannot "
            "analyze input text. Re-export the fine-tuned trainer.model."
        )


def load_text_model(model_dir: Path):
    """Load the fine-tuned model and tokenizer exclusively from local files."""
    model_dir = Path(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    validate_text_model(model)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        use_fast=True,
    )
    model.eval()
    return model, tokenizer