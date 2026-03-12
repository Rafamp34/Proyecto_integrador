import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.cnn_classifier import CNNClassifier

# ── Configuración ──────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR    = Path("data/cifar10")
CKPT_DIR    = Path("checkpoints")
BATCH_SIZE  = 128
EPOCHS_FROZEN   = 5    # Fase 1: solo entrenamos la cabeza
EPOCHS_UNFROZEN = 10   # Fase 2: fine-tuning completo
LR_FROZEN   = 1e-3
LR_UNFROZEN = 1e-4

# ── Transforms ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize(224),                        # ResNet espera 224x224
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=8),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

val_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])


def get_loaders():
    full_train = datasets.CIFAR10(DATA_DIR, train=True,
                                  download=True, transform=train_transform)
    test_ds    = datasets.CIFAR10(DATA_DIR, train=False,
                                  download=True, transform=val_transform)

    # 80/20 split del train para validación
    n_val = int(len(full_train) * 0.2)
    train_ds, val_ds = random_split(
        full_train, [len(full_train) - n_val, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = model(imgs)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(imgs)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(imgs)

    return total_loss / total, correct / total


def train():
    CKPT_DIR.mkdir(exist_ok=True)
    train_loader, val_loader, test_loader = get_loaders()

    model     = CNNClassifier(freeze_backbone=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # ── Fase 1: backbone congelado ──────────────────────────
    print("=== Fase 1: entrenando solo la cabeza ===")
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FROZEN
    )
    best_acc = 0.0

    for epoch in range(1, EPOCHS_FROZEN + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion)
        print(f"[{epoch:02d}/{EPOCHS_FROZEN}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.3f}")
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), CKPT_DIR / "cnn_best.pth")

    # ── Fase 2: fine-tuning completo ────────────────────────
    print("\n=== Fase 2: fine-tuning completo ===")
    model.unfreeze_backbone()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_UNFROZEN)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_UNFROZEN
    )

    for epoch in range(1, EPOCHS_UNFROZEN + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion)
        scheduler.step()
        print(f"[{epoch:02d}/{EPOCHS_UNFROZEN}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.3f}")
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), CKPT_DIR / "cnn_best.pth")

    # ── Test final ──────────────────────────────────────────
    model.load_state_dict(torch.load(CKPT_DIR / "cnn_best.pth"))
    _, test_acc = run_epoch(model, test_loader, criterion)
    print(f"\nTest accuracy: {test_acc:.4f}  |  Best val: {best_acc:.4f}")
    print(f"Checkpoint guardado en {CKPT_DIR / 'cnn_best.pth'}")


if __name__ == "__main__":
    train()