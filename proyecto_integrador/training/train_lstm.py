import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.lstm_generator import LSTMGenerator

# ── Configuración ──────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH  = Path("data/descriptions.json")
CKPT_DIR   = Path("checkpoints")
BATCH_SIZE = 64
EPOCHS     = 20
LR         = 1e-3


def get_loader():
    from utils.data_loader import TextDescriptionDataset
    dataset = TextDescriptionDataset(DATA_PATH, seq_len=16, min_freq=1)  # min_freq=1 en corpus pequeño
    loader  = DataLoader(dataset, BATCH_SIZE, shuffle=True, num_workers=2)
    return loader, dataset.vocab_size, dataset.num_classes


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for class_idx, input_ids, target_ids in loader:
            class_idx  = class_idx.to(DEVICE)
            input_ids  = input_ids.to(DEVICE)
            target_ids = target_ids.to(DEVICE)

            logits = model(class_idx, input_ids)
            loss   = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * class_idx.size(0)

    return total_loss / len(loader.dataset)


def main():
    CKPT_DIR.mkdir(exist_ok=True)
    loader, vocab_size, num_classes = get_loader()

    model     = LSTMGenerator(vocab_size, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignora tokens de padding
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, loader, criterion, optimizer)
        print(f"[{epoch:02d}/{EPOCHS}] loss={train_loss:.4f}")

        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), CKPT_DIR / "lstm_best.pth")

    print(f"\nMejor loss: {best_loss:.4f} — checkpoint en {CKPT_DIR / 'lstm_best.pth'}")


if __name__ == "__main__":
    main()
