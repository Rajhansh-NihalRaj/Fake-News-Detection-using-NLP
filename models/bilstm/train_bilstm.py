import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


TRAIN_FILE = "data/processed/train.csv"
VALIDATION_FILE = "data/processed/validation.csv"
TEST_FILE = "data/processed/test.csv"

MODEL_DIR = "models/saved"
MODEL_FILE = os.path.join(MODEL_DIR, "bilstm_model.pth")
VOCAB_FILE = os.path.join(MODEL_DIR, "bilstm_vocab.npy")

MAX_VOCAB_SIZE = 3000
MAX_LENGTH = 300

EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 1
DROPOUT = 0.5

BATCH_SIZE = 8
EPOCHS = 12
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
PATIENCE = 3

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def build_vocabulary(texts):

    counter = Counter()

    for text in texts:

        tokens = str(text).split()

        counter.update(tokens)

    most_common = counter.most_common(
        MAX_VOCAB_SIZE - 2
    )

    vocab = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    for word, _ in most_common:

        if word not in vocab:

            vocab[word] = len(vocab)

    return vocab


def text_to_sequence(text, vocab):

    tokens = str(text).split()

    sequence = []

    for token in tokens:

        index = vocab.get(
            token,
            vocab[UNK_TOKEN]
        )

        sequence.append(index)

    sequence = sequence[:MAX_LENGTH]

    if len(sequence) < MAX_LENGTH:

        sequence += [
            vocab[PAD_TOKEN]
        ] * (MAX_LENGTH - len(sequence))

    return sequence


class NewsDataset(Dataset):

    def __init__(self, dataframe, vocab):

        self.texts = dataframe[
            "clean_text"
        ].fillna("").tolist()

        self.labels = dataframe[
            "label"
        ].astype(int).tolist()

        self.vocab = vocab

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        sequence = text_to_sequence(
            self.texts[index],
            self.vocab
        )

        sequence = torch.tensor(
            sequence,
            dtype=torch.long
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return sequence, label


class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc = nn.Linear(
            hidden_dim * 2,
            1
        )

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(
            embedded
        )

        forward_hidden = hidden[-2]

        backward_hidden = hidden[-1]

        hidden_state = torch.cat(
            (
                forward_hidden,
                backward_hidden
            ),
            dim=1
        )

        hidden_state = self.dropout(
            hidden_state
        )

        output = self.fc(
            hidden_state
        )

        return output.squeeze(1)


def get_device():

    if torch.backends.mps.is_available():

        print(
            "Using Apple Metal GPU (MPS)"
        )

        return torch.device("mps")

    print(
        "MPS unavailable. Using CPU."
    )

    return torch.device("cpu")


def evaluate(model, loader, device):

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for sequences, labels in loader:

            sequences = sequences.to(device)
            labels = labels.to(device)

            outputs = model(
                sequences
            )

            predicted = (
                torch.sigmoid(outputs) >= 0.5
            ).long()

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual.extend(
                labels.cpu().numpy().astype(int)
            )

    accuracy = accuracy_score(
        actual,
        predictions
    )

    return accuracy, actual, predictions


def main():

    set_seed()

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    print("=" * 60)
    print("IMPROVED BiLSTM FAKE NEWS CLASSIFIER")
    print("=" * 60)

    train_df = pd.read_csv(
        TRAIN_FILE
    )

    validation_df = pd.read_csv(
        VALIDATION_FILE
    )

    test_df = pd.read_csv(
        TEST_FILE
    )

    print(
        f"Training samples: {len(train_df)}"
    )

    print(
        f"Validation samples: {len(validation_df)}"
    )

    print(
        f"Test samples: {len(test_df)}"
    )

    print("\nBuilding vocabulary...")

    vocab = build_vocabulary(
        train_df["clean_text"]
    )

    print(
        f"Vocabulary size: {len(vocab)}"
    )

    np.save(
        VOCAB_FILE,
        vocab,
        allow_pickle=True
    )

    train_dataset = NewsDataset(
        train_df,
        vocab
    )

    validation_dataset = NewsDataset(
        validation_df,
        vocab
    )

    test_dataset = NewsDataset(
        test_df,
        vocab
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    device = get_device()

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)

    fake_count = (
        train_df["label"] == 0
    ).sum()

    real_count = (
        train_df["label"] == 1
    ).sum()

    pos_weight = torch.tensor(
        [fake_count / real_count],
        dtype=torch.float32
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print("\nStarting training...")

    best_validation_accuracy = 0.0
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for sequences, labels in train_loader:

            sequences = sequences.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                sequences
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss / len(train_loader)
        )

        validation_accuracy, _, _ = evaluate(
            model,
            validation_loader,
            device
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Validation Accuracy: "
            f"{validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:

            best_validation_accuracy = (
                validation_accuracy
            )

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_FILE
            )

        else:

            epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print(
                    "\nEarly stopping triggered."
                )

                break

    print("\nBest validation accuracy:")

    print(
        f"{best_validation_accuracy:.4f}"
    )

    print("\nLoading best model...")

    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location=device
        )
    )

    test_accuracy, actual, predictions = evaluate(
        model,
        test_loader,
        device
    )

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    print(
        f"Test Accuracy: {test_accuracy:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predictions,
            target_names=[
                "Fake",
                "Real"
            ],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            actual,
            predictions
        )
    )

    print("\nSaved model:")
    print(
        MODEL_FILE
    )

    print("\nSaved vocabulary:")
    print(
        VOCAB_FILE
    )


if __name__ == "__main__":
    main()