# Key-Value Memory Network for Biography Question Answering

This project implements a single-hop Key-Value Memory Network (KVMemNet) in PyTorch and trains it to answer questions from structured Wikipedia biography data. It explores attention-based retrieval without using a transformer: a question attends to a set of keys (biographical relations), produces a weighted representation of their values, and retrieves the most similar answer.

The complete implementation, experiments, plots, and report are in [`key_value_memory_network.ipynb`](key_value_memory_network.ipynb).

## Project overview

The notebook walks through the complete machine-learning workflow:

1. Download and parse the [Wikipedia Biography Dataset](https://github.com/rlebret/wikipedia-biography-dataset).
2. Retain biography records containing an `office` field and remove image-related metadata.
3. Normalize and tokenize the text, build a vocabulary, and represent text as multi-hot vectors.
4. Implement a batched, single-hop KVMemNet from scratch.
5. Validate the model and training loop on synthetic data.
6. Generate templated question-answer examples from real biography records.
7. Train and evaluate the model with PyTorch `Dataset` and `DataLoader` utilities.
8. Answer natural-language questions using keyword-based relation matching and NLTK named-entity recognition.

## Model architecture

The model contains two learned linear projections:

- `A` embeds questions, keys, and values into the same 32-dimensional space.
- `B` embeds candidate answers for comparison with the network output.

For a question vector `x`, key matrix `keys`, and value matrix `values`, the forward pass is:

```text
q = A(x)
k = A(keys)
v = A(values)
p = softmax(q · kᵀ)
o = p · v
```

The attention distribution `p` identifies relevant relations. The resulting vector `o` is compared with values embedded by `B`, and the value with the highest similarity score is selected. Training uses cross-entropy loss over these scores.

This implementation supports batched inputs, but performs one retrieval hop. It is based on the architecture described in [Key-Value Memory Networks for Directly Reading Documents](https://arxiv.org/abs/1606.03126).

## Data preparation

The source dataset consists of Wikipedia biography infoboxes. The notebook converts them into a nested dictionary with the following general form:

```python
DB[person] = {
    "birth_date": "...",
    "birth_place": "...",
    "spouse": "...",
    "office": "...",
    # ...
}
```

Only records with an `office` relation are retained, focusing the experiment on politicians. Image fields are removed, compound values are reconstructed, and the resulting text is used to build `VOCAB`. Both objects can be cached as `DB.pkl` and `VOCAB.pkl`.

The real-data experiment generates questions from 12 relation templates:

- birth and death dates
- birth and death places
- spouse
- political party
- alma mater
- office
- term start and end
- predecessor and successor

Values longer than 30 words are excluded to reduce noisy examples. Although the notebook report mentions roughly 318,000 generated examples, the saved execution output shows 40,786 processed biography records; training uses a random sample of 10,000 generated question-answer examples.

## Training

The main experiment uses:

| Setting | Value |
| --- | ---: |
| Embedding dimension | 32 |
| Epochs | 5 |
| Learning rate | 0.01 |
| Training sample | 10,000 questions |
| Evaluation split | 10% |
| Batch size | 64 |
| Evaluation interval | Every 50 batches |

Variable-length key/value collections are padded by a custom collation function. During training, the model:

1. attends over the relations available for each person;
2. produces a weighted value representation;
3. embeds all candidate values with layer `B`;
4. computes batched similarity scores; and
5. optimizes cross-entropy against the correct relation index.

The notebook also includes a 25-example synthetic dataset and a 50-epoch synthetic training loop for verifying that the implementation converges before training on biography data.

## Results

The notebook reports rapidly decreasing loss over five epochs. Incremental evaluation accuracy rises quickly and plateaus near **73.5%**. Two evaluations on independently sampled sets of 2,000 generated examples produced:

- **74.40% accuracy**
- **75.00% accuracy**

These results should be interpreted cautiously. The 10% incremental evaluation split is separated from its corresponding training subset, but the later 2,000-example checks are random samples from the same generated data pool rather than a fixed held-out test split. The notebook does not set random seeds, so exact results are not reproducible across runs.

## Natural-language question answering

The `answer_question()` pipeline:

1. maps phrases such as `born`, `married`, or `who succeeded` to a database relation;
2. extracts a person with NLTK named-entity recognition;
3. retrieves that person's available keys and values;
4. vectorizes the question and memory entries; and
5. returns the value receiving the highest model score.

Example questions include:

```text
When was Alexander Hamilton born?
When did Charles Duncan Griffith die?
Who was W. B. Kinne married to?
Where did Gawain Westray Bell go to college?
```

## Limitations

- Entity extraction and relation detection are heuristic and may fail on unfamiliar wording.
- Keyword matching does not guarantee that the model will retrieve the intended relation.
- The notebook demonstrates an incorrect response to `Who was Lorna Milne?`, returning her birthplace instead of her occupation or office.
- Biography parsing relies on regular expressions and may lose complex infobox content.
- Multi-hot representations discard word order and frequency.
- Padding is not masked in attention, so padded keys can receive probability mass.
- The saved model path and Google Drive integration are specific to Google Colab.
- The notebook contains a few environment-specific or typographical issues that may require correction outside its original runtime (for example, the PyTorch optimizer import and some indented cells).

## Requirements

- Python 3
- PyTorch
- NumPy
- NLTK
- Matplotlib
- tqdm
- Unidecode
- Jupyter Notebook or Google Colab

The notebook also imports `pickle` for processed-data caching and downloads the NLTK tokenizer, tagger, chunker, and word-list resources used for entity recognition.

## Running the notebook

Open the notebook in Jupyter or Google Colab and run the cells in order:

```bash
jupyter notebook key_value_memory_network.ipynb
```

The data download is approximately 339 MB before extraction. The original workflow assumes a CUDA-enabled Colab runtime and mounts Google Drive to load `kvmemnet_model.pt`. To run locally, replace the Colab mount and `/content/drive/MyDrive/...` paths with local paths, allow automatic CPU selection, and ensure the required NLTK resources are installed.

The major notebook sections are:

- **Part A:** Download and process data
- **Part B:** Implement the KVMemNet
- **Part C:** Train on synthetic data
- **Part D:** Train and evaluate on biography data
- **Part E:** Use the model for question answering
- **Part F:** Report findings and limitations

## Repository contents

```text
.
├── key_value_memory_network.ipynb  # implementation, experiments, and report
└── README.md                       # project documentation
```
