"""AI-class index resolution. Fails closed unless a mapping is verified."""

# Each override must be tied to a public source and the checkpoint revision
# whose label order was verified.
VERIFIED_AI_INDEX = {
    # The model card's usage example reads probs[0][1] as AI-generated.
    # Source: https://huggingface.co/coai/roberta-ai-detector-v2/tree/d38284c73a8bbad3526f17c2af082ffffb6fb675
    # Revision: d38284c73a8bbad3526f17c2af082ffffb6fb675 (gated)
    "coai/roberta-ai-detector-v2": 1,
}

VERIFIED_MODEL_REVISIONS = {
    "coai/roberta-ai-detector-v2": "d38284c73a8bbad3526f17c2af082ffffb6fb675",
}


def get_ai_idx(id2label):
    ai_labels = {
        "ai", "fake", "chatgpt", "generated", "machine", "gpt",
        "ai generated", "machine generated", "chatgpt generated",
    }
    matches = []
    for index, label in id2label.items():
        normalized = str(label).strip().lower().replace("_", " ").replace("-", " ")
        if normalized in ai_labels:
            matches.append(int(index))
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        "Could not identify exactly one AI class from model labels "
        f"{id2label!r}; refusing to guess. Verify the model card and add an "
        "explicit, documented mapping before running this detector."
    )


def get_ai_idx_for_model(model_id, id2label):
    """Use a cited override if present; otherwise infer or fail closed."""
    if model_id in VERIFIED_AI_INDEX:
        index = VERIFIED_AI_INDEX[model_id]
        if index not in {int(label_index) for label_index in id2label}:
            raise ValueError(
                f"Verified AI index {index} is not present in labels "
                f"{id2label!r} for {model_id}."
            )
        return index
    return get_ai_idx(id2label)
