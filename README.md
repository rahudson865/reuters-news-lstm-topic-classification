# Reuters Newswire — LSTM Topic Classification

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, TensorFlow, Keras, NumPy, scikit-learn, Matplotlib

## Project overview

This project explores how recurrent neural networks can classify news articles according to their subject matter. Using the Reuters newswire corpus, the analysis consolidates 46 original topic labels into five broader categories: earnings, acquisitions, finance, commodities, and economy. The objective is to evaluate whether a stacked Long Short-Term Memory (LSTM) network can learn patterns in tokenized financial and business news and use those patterns to assign articles to meaningful categories.

Originally developed for undergraduate Applied AI coursework at the University of Tennessee, Knoxville, this repository preserves the original notebook and its recorded outputs, while providing a reproducible training script, visual summaries, and a revised evaluation protocol that reserves a separate test set.

## Data

The [Keras Reuters newswire dataset](https://keras.io/api/datasets/reuters/) consists of 11,228 pre-tokenized articles across 46 original labels. The coursework-defined grouping retains every label; it is a project-specific taxonomy, not an official Reuters classification scheme.

| Grouped theme | Original training split | Original test split |
|---|---:|---:|
| Earnings | 3,159 | 813 |
| Acquisitions | 1,949 | 474 |
| Finance | 1,042 | 264 |
| Commodities | 1,894 | 479 |
| Economy | 938 | 216 |
| **Total** | **8,982** | **2,246** |

![Distribution of the five grouped news topics](figures/class_distribution.png)

The source dataset is downloaded and cached automatically by Keras when training begins. No article corpus or model weights are redistributed in this repository. The counts above are transcribed from the original notebook.

## Methodology

1. Load the pre-tokenized Reuters newswire sequences with a vocabulary limited to 5,000 token IDs.
2. Map the 46 original labels into five mutually exclusive themes.
3. Pre-pad shorter sequences and pre-truncate longer sequences to a length of 200 tokens.
4. Learn 64-dimensional trainable token embeddings.
5. Pass embedded sequences through two LSTM layers with 128 and 64 units, respectively, using dropout to reduce overfitting.
6. Use a 32-unit dense layer and five-class softmax output to estimate topic probabilities.
7. Evaluate overall accuracy, per-class precision and recall, macro F1, and a confusion matrix against the held-out test set.

The original length distribution indicated that 79.1% of training sequences contained at most 200 tokens. This supports the chosen maximum sequence length, though truncation can remove informative material from longer articles.

![Original article-length histogram](figures/original_article_lengths.png)

### Network architecture

| Layer | Configuration |
|---|---|
| Input | 200 token IDs |
| Embedding | 5,000 × 64 |
| LSTM | 128 units; returns sequences |
| Dropout | 0.30 |
| LSTM | 64 units |
| Dropout | 0.30 |
| Dense | 32 units; ReLU |
| Output | 5 units; softmax |

The original model summary contained 470,469 trainable parameters. Training used Adam, categorical cross-entropy, a batch size of 32, and a target of five epochs. The new script uses sparse categorical cross-entropy with integer class labels, which has the same objective as one-hot categorical cross-entropy.

## Recorded coursework results

The archived notebook contains two completed epochs and a partially completed third epoch of the planned five-epoch training run. Only the completed epoch records are used below.

| Completed epoch | Training accuracy | Original validation accuracy |
|---|---:|---:|
| 1 | 63.30% | 71.68% |
| 2 | 76.88% | 79.83% |

![Recorded learning curve for the two completed epochs](figures/original_learning_curve.png)

The original validation set was the supplied Reuters test split. Therefore, those validation scores are **not independent final test results**. The saved notebook does not contain a final classification report, confusion matrix, or completed five-epoch result. These results are not invented.

## Reproduce the archived figures

From the project directory, create and activate a virtual environment if one is not already active:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report.py
python -m unittest discover -s tests
```

This lightweight workflow regenerates the class distribution and original learning curve from the recorded tables. It does not train a model.

## Complete the model training

For compatible Python and TensorFlow installations:

```bash
python -m pip install -r requirements-training.txt
python train.py
```

The script downloads Reuters, divides the original training partition into a stratified 80/20 training/validation split, and selects the checkpoint with the lowest validation loss. It uses the untouched supplied test partition for its final evaluation.

The five-epoch workflow may take several minutes or longer depending on the machine. A shorter run can check that the workflow executes:

```bash
python train.py --epochs 1 --output runs/smoke
```

For a new full run after a previous attempt, choose an unused output directory with `--output`. The default is `results/retrained/`, which is suitable for retaining the completed evaluation artifacts in GitHub. Model checkpoints are ignored by Git.

The local training dependencies are intended for platforms with TensorFlow 2.20/2.21 wheels, including compatible Apple Silicon installations using Python 3.13. Intel Macs running Python 3.13 can use a supported Google Colab runtime instead; see [training options](docs/training.md).

### Generated outputs

| File within results/retrained/ | Description |
|---|---|
| training_history.csv | Training and validation loss and accuracy by epoch |
| metrics.json | Final test metrics, class report, confusion matrix, and majority-class baseline |
| test_predictions.csv | Actual and predicted theme labels by test-row index |
| confusion_matrix.png | Held-out test confusion matrix |
| learning_curve.png | Completed training and validation curves |
| best.keras | Best model checkpoint (local only; excluded from Git) |

No completed retraining results are included before the new script is run.

## Applications and limitations

Automated topic classification can support document organization, content routing, news monitoring, and information retrieval. The data is historical, the five themes are manually consolidated, and the groups are not equally represented. The larger categories may consequently have an advantage in overall accuracy. Macro F1 and class-level performance help reveal whether smaller groups are classified effectively.

The model is an educational benchmark rather than a production news-classification service. Its vocabulary and training examples may not represent current financial terminology or other domains. The archived classroom run was incomplete, and retrained results should be reported separately because the validation protocol has changed.

## Repository structure

```text
.
├── docs/
│   ├── data_dictionary.md
│   ├── model_card.md
│   └── training.md
├── figures/
├── notebooks/original_lstm.ipynb
├── results/
├── tests/test_prepare.py
├── prepare.py
├── report.py
├── train.py
├── requirements.txt
└── requirements-training.txt
```

Original coursework: Applied AI, University of Tennessee, Knoxville, Spring 2026. The original lab instructions retain their attribution. The Reuters data is sourced through Keras.
