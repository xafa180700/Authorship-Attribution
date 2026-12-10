import os
import json
import glob
import random
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, load_npz, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from collections import Counter
from tqdm import tqdm

DATA_DIR = "data/censored"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42

# Vocabulary limits
MAX_WORD_FEATURES = 300_000
MAX_CHAR_FEATURES = 200_000

MIN_DF = 10

# Training
BATCH_SIZE = 8192
EPOCHS = 1  # TODO maybe increase this
LEARNING_RATE = 0.05
WEIGHT_DECAY = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


def load_json_files(directory):
    files = sorted(
        glob.glob(os.path.join(directory, "*.json")))

    texts = []
    labels = []
    speech_ids = []

    party_mapping = {
        "D": 0,
        "d": 0,
        "R": 1,
        "r": 1
    }

    for file in files:

        print("Loading:", file)

        with open(file, "r", encoding="utf-8") as f:
            records = json.load(f)

        for record in records:

            text = record.get("text")
            party = record.get("speaker_party")
            speech_id = record.get("speech_ID")

            if not isinstance(text, str) or not text.strip():
                continue

            if party is None:
                continue

            if party != ("R" or "D"):
                continue

            party = party_mapping.get(
                str(party).strip().lower()
            )

            if party is None:
                continue

            texts.append(text)
            labels.append(party)
            speech_ids.append(speech_id)

        del records

    print("Total speeches:", len(texts))
    print("Party distribution:", Counter(labels))

    return texts, np.array(labels, dtype=np.int64), speech_ids


texts, labels, speech_ids = load_json_files(DATA_DIR)

indices = np.arange(len(texts))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.05,
    train_size=0.2,  # TODO maybe increase this to train on more data
    random_state=SEED,
    stratify=labels
)

X_train = [texts[i] for i in train_idx]
X_test = [texts[i] for i in test_idx]

y_train = labels[train_idx]
y_test = labels[test_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Word n-grams
word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 3),
    min_df=MIN_DF,
    max_features=MAX_WORD_FEATURES,
    sublinear_tf=True,
    dtype=np.float32
)

# Character n-grams
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=MIN_DF,
    max_features=MAX_CHAR_FEATURES,
    sublinear_tf=True,
    dtype=np.float32
)

print("Fitting word vectorizer...")

X_train_word = word_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)

print("Fitting character vectorizer...")

X_train_char = char_vectorizer.fit_transform(X_train)
X_test_char = char_vectorizer.transform(X_test)

# Combine sparse matrices
X_train_sparse = hstack(
    [X_train_word, X_train_char],
    format="csr",
    dtype=np.float32
)

X_test_sparse = hstack(
    [X_test_word, X_test_char],
    format="csr",
    dtype=np.float32
)

print("Training matrix:", X_train_sparse.shape)
print("Testing matrix:", X_test_sparse.shape)

# Persist feature matrices
save_npz(
    os.path.join(OUTPUT_DIR, "X_train.npz"),
    X_train_sparse
)

save_npz(
    os.path.join(OUTPUT_DIR, "X_test.npz"),
    X_test_sparse
)

joblib.dump(
    word_vectorizer,
    os.path.join(OUTPUT_DIR, "word_vectorizer.pkl")
)

joblib.dump(
    char_vectorizer,
    os.path.join(OUTPUT_DIR, "char_vectorizer.pkl")
)

del X_train_word, X_test_word
del X_train_char, X_test_char


class SparseLogisticRegression(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        # x is a sparse COO tensor
        output = torch.sparse.mm(
            x,
            self.linear.weight.T
        )

        output = output + self.linear.bias

        return output.squeeze(1)


# Load feature matrices
X_train_sparse = load_npz(
    os.path.join(OUTPUT_DIR, "X_train.npz")
).tocsr()

X_test_sparse = load_npz(
    os.path.join(OUTPUT_DIR, "X_test.npz")
).tocsr()

input_dim = X_train_sparse.shape[1]

model = SparseLogisticRegression(
    input_dim
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print(model)
print("Input features:", input_dim)


def sparse_batch_to_gpu(matrix, indices):
    batch = matrix[indices].tocoo()

    indices_tensor = torch.tensor(
        np.vstack([
            batch.row,
            batch.col
        ]),
        dtype=torch.long,
        device=DEVICE
    )

    values_tensor = torch.tensor(
        batch.data,
        dtype=torch.float32,
        device=DEVICE
    )

    sparse_tensor = torch.sparse_coo_tensor(
        indices_tensor,
        values_tensor,
        size=batch.shape,
        device=DEVICE
    ).coalesce()

    return sparse_tensor


def train_epoch(
        model,
        matrix,
        targets,
        optimizer,
        batch_size
):
    model.train()

    permutation = np.random.permutation(len(targets))

    total_loss = 0.0

    for start in tqdm(
            range(0, len(targets), batch_size),
            desc="Training"
    ):
        batch_indices = permutation[
                        start:start + batch_size
                        ]

        X_batch = sparse_batch_to_gpu(
            matrix,
            batch_indices
        )

        y_batch = torch.tensor(
            targets[batch_indices],
            dtype=torch.float32,
            device=DEVICE
        )

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(
            logits,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(batch_indices)

        del X_batch, y_batch, logits, loss

    return total_loss / len(targets)


for epoch in range(EPOCHS):
    loss = train_epoch(
        model,
        X_train_sparse,
        y_train,
        optimizer,
        BATCH_SIZE
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {loss:.5f}"
    )

    torch.save(
        model.state_dict(),
        os.path.join(
            OUTPUT_DIR,
            "classifier.pt"
        )
    )


def predict(model, matrix, batch_size=8192):
    model.eval()

    all_probabilities = []

    with torch.no_grad():
        for start in tqdm(
                range(0, matrix.shape[0], batch_size),
                desc="Predicting"
        ):
            indices = np.arange(
                start,
                min(start + batch_size, matrix.shape[0])
            )

            X_batch = sparse_batch_to_gpu(
                matrix,
                indices
            )

            logits = model(X_batch)

            probabilities = torch.sigmoid(logits)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    return np.array(all_probabilities)


probabilities = predict(
    model,
    X_test_sparse
)

predictions = (probabilities >= 0.5).astype(int)

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, probabilities)
)

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Democrat", "Republican"]
    )
)

print(
    "Confusion matrix:\n",
    confusion_matrix(y_test, predictions)
)

word_features = word_vectorizer.get_feature_names_out()
char_features = char_vectorizer.get_feature_names_out()

feature_names = np.concatenate([
    word_features,
    char_features
])

coefficients = (
    model.linear.weight
    .detach()
    .cpu()
    .numpy()
    .flatten()
)

# Most Democrat-associated features
democrat_indices = np.argsort(coefficients)[:50]

# Most Republican-associated features
republican_indices = np.argsort(coefficients)[-50:][::-1]

print("\nDEMocrat-associated features")

for idx in democrat_indices:
    print(
        feature_names[idx],
        coefficients[idx]
    )

print("\nRepublican-associated features")

for idx in republican_indices:
    print(
        feature_names[idx],
        coefficients[idx]
    )
