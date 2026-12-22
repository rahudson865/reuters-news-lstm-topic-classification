# Training locally or in Colab

## Local

Check the architecture of the active Python environment:

```bash
python -c "import platform; print(platform.machine())"
```

An Apple Silicon environment typically reports arm64. TensorFlow 2.20/2.21 provides macOS ARM64 wheels for Python 3.13; verify compatibility with the active operating system and Python using [TensorFlow's platform guide](https://www.tensorflow.org/install/pip). If the local interpreter reports x86_64 and TensorFlow cannot be installed, avoid changing the working environment simply for this project.

Run the lightweight report and tests regardless of whether a suitable local TensorFlow wheel is available.

## Google Colab alternative

1. Upload the project ZIP to the Colab session's Files panel.
2. Unzip it and enter the extracted directory:

```python
!unzip -q /content/reuters-news-lstm-topic-classification.zip -d /content
%cd /content/reuters-news-lstm-topic-classification
```

3. Use a fresh runtime with TensorFlow and scikit-learn available, then run:

```python
!python -c "import tensorflow, sklearn; print(tensorflow.__version__, sklearn.__version__)"
!python train.py
```

If required packages are unavailable, install compatible versions in that runtime before starting training. A GPU runtime is optional.
4. Download the completed evaluation artifacts to the local project at `results/retrained/`. Do not add the model checkpoint to Git.

The original notebook is retained as a historical record. Use the new training script when producing final held-out evaluation metrics.
