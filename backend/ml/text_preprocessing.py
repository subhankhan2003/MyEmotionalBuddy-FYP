def tokenize_text(tokenizer, text: str, max_length: int = 512):
    normalized = text.strip()
    if not normalized:
        raise ValueError("Text cannot be empty.")
    return tokenizer(
        normalized,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        return_token_type_ids=False,
    )