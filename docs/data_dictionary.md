# Data dictionary

## Source data

The Keras Reuters dataset contains variable-length sequences of integer token IDs and one original topic ID per article. See the [Keras dataset documentation](https://keras.io/api/datasets/reuters/).

| Field | Meaning |
|---|---|
| token sequence | Ordered token IDs; vocabulary restricted to IDs below 5,000 |
| 0 | Padding |
| 1 | Start-of-sequence indicator |
| 2 | Out-of-vocabulary indicator |
| original topic | Integer from 0 to 45 |
| grouped theme | Integer from 0 to 4, converted using the lab's grouping |

## Grouped label mapping

| ID | Theme | Original label IDs |
|---:|---|---|
| 0 | earnings | 3 |
| 1 | acquisitions | 4 |
| 2 | finance | 8, 12, 19, 20, 40 |
| 3 | commodities | 0, 1, 2, 5, 6, 9, 10, 14, 15, 16, 17, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 37, 38, 39, 41, 42, 44, 45 |
| 4 | economy | 7, 11, 13, 18, 21, 29, 30, 34, 35, 36, 43 |

Every original label is mapped exactly once. These groups reflect the coursework's analytical choices.

## Recorded tables

- `original_class_counts.csv`: grouped theme and count in each supplied split.
- `original_completed_epochs.csv`: epoch number (1-based), training and validation accuracy (fractions), and training and validation cross-entropy loss, transcribed from completed epoch logs.

## Retrained evaluation

- `test_predictions.csv`: zero-based row index in the supplied test partition, actual theme, and predicted theme.
- `training_history.csv`: Keras epoch index (zero-based), training accuracy and loss, and validation accuracy and loss.
- `metrics.json`: run configuration, split sizes, selected epoch (1-based), held-out test accuracy, macro F1, training-majority baseline accuracy on test data, class report, and confusion matrix.
