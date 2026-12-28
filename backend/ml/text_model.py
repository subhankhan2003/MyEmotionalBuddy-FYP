from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_text_model(model_dir: Path):
    """Load the fine-tuned model and tokenizer exclusively from local files."""
    model_dir = Path(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        use_fast=True,
    )
    model.eval()
    return model, tokenizer