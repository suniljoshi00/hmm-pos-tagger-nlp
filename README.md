# HMM POS Tagger

This project implements a Hidden Markov Model (HMM) for Part-of-Speech (POS) tagging using English Web Treebank (UD) data.

## Project Structure

### Code Files
- **`main.py`**: The entry point of the application. It orchestrates the data loading, preprocessing, model training, decoding (testing), and evaluation.
- **`data_loader.py`**: Contains utilities for parsing CoNLL-U data files and preprocessing text (handling unknown words/vocabulary).
- **`hmm.py`**: Defines the `HMM` class. It handles training (calculating transition, emission, and initial probabilities) and provides probability lookup methods.
- **`viterbi.py`**: Implements the Viterbi algorithm (`viterbi_decode`) to efficiently find the most probable sequence of POS tags for a given sentence.

### Data
The `dataset/` directory contains the Universal Dependencies data:
- `en_ewt-ud-train.conllu`: Training data
- `en_ewt-ud-dev.conllu`: Development data
- `en_ewt-ud-test.conllu`: Test data

## Usage
Run the main script to train the model and evaluate it on the test set:
```bash
python3 main.py
```
