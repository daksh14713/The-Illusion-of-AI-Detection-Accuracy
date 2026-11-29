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
