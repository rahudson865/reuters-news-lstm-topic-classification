"""Dataset grouping and pre-padding, equivalent to the original notebook."""
import numpy as np

THEMES = ("earnings", "acquisitions", "finance", "commodities", "economy")
GROUPS = (
    (3,),
    (4,),
    (8, 12, 19, 20, 40),
    (0, 1, 2, 5, 6, 9, 10, 14, 15, 16, 17, 22, 23, 24, 25, 26, 27,
     28, 31, 32, 33, 37, 38, 39, 41, 42, 44, 45),
    (7, 11, 13, 18, 21, 29, 30, 34, 35, 36, 43),
)
THEME_MAP = {label: theme for theme, labels in enumerate(GROUPS) for label in labels}
VOCAB_SIZE = 5000
MAX_LENGTH = 200


def group_labels(labels):
    return np.array([THEME_MAP[int(label)] for label in labels], dtype=np.int64)


def pad_sequences(sequences, max_length=MAX_LENGTH):
    if max_length < 1:
        raise ValueError("max_length must be positive")
    result = np.zeros((len(sequences), max_length), dtype=np.int32)
    for i, sequence in enumerate(sequences):
        tokens = np.asarray(sequence, dtype=np.int32)[-max_length:]
        if tokens.size:
            if np.any(tokens < 0) or np.any(tokens >= VOCAB_SIZE):
                raise ValueError("token outside the vocabulary")
            result[i, -len(tokens):] = tokens
    return result
