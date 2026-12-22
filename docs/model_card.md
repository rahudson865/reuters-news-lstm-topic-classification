# Model card — Stacked LSTM Reuters classifier

**Author:** Reese (Reezy) Hudson

## Model details

A trainable embedding layer, two LSTM layers, two dropout layers, a dense ReLU layer, and a five-unit softmax output. The model accepts a sequence of 200 integer token IDs and estimates probabilities across the five coursework-specific news themes.

## Intended use

Educational comparison of sequence-model performance on historical news topic classification. Potential applications include document routing and organizing news archives. Not intended for trading decisions, high-stakes decisions, or classification without evaluation against a representative target corpus.

## Dataset and evaluation

Data is obtained from the Keras Reuters newswire dataset, comprising 11,228 articles. The coursework groups the original 46 labels into five categories. The new workflow uses stratified training and validation subsets of the original training partition, while reserving the original test partition for evaluation. The best model is selected by validation loss.

## Performance status

The original notebook completed two epochs; it recorded 79.83% validation accuracy at epoch two using the supplied test partition as validation. This is not an independent final test accuracy. No final retrained metrics are included until training is performed.

## Limitations

Historical vocabulary, manual grouping, class imbalance, sequence truncation, and distribution shift limit generalizability. The training seed is configurable, but numerical results may vary across devices and software versions. Macro F1 and per-class metrics should accompany overall accuracy.
