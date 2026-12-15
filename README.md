# crystal-embeddings

Embed crystals, written as crystal-dsl strings, and predict
their properties (starting with band gap) from the embedding.

## Setup

```
pip install -e ../crystal-dsl
pip install -r requirements.txt
```

## Usage

```
# 1. build the frozen dataset (once)
python -m embeddings_models.dataset --version v1
#    (reuse an existing JARVIS download with --jarvis-dir)

# 2. train and evaluate a config
python -m embeddings_models.train configs/v1.json

# tests
pytest
```

Every run appends a row to `data/embeddings_exploration/results.csv`, so runs
can be compared in one table. `data/` is gitignored.

## Model v1

Each site is its element (periodic-table group, period and f-block position)
and Wyckoff position (letter and multiplicity). The site vectors are averaged,
weighted by multiplicity, and combined with the space group and lattice to give
the embedding `z`, which a linear layer maps to the band gap. v1 ignores the
free atomic coordinates.
