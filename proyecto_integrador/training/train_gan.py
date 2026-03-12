import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.conditional_gan import Generator, Discriminator

# ── Configuración ──────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR    = Path("data/cifar10")
CKPT_DIR    = Path("checkpoints")
BATCH_SIZE  = 128
EPOCHS      = 50
LR          = 2e-4
LATENT_DIM  = 100
NUM_CLASSES = 10
IMG_CHANNELS = 3


def get_loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),  # [-1, 1] para Tanh del generador
    ])
    dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform)
    return DataLoader(dataset, BATCH_SIZE, shuffle=True, num_workers=2)


def train_step_discriminator(disc, gen, opt_d, criterion, real_imgs, labels):
    batch = real_imgs.size(0)

    # Etiquetas suavizadas: reales=0.9, falsas=0.0 (label smoothing)
    real_labels = torch.full((batch, 1), 0.9, device=DEVICE)
    fake_labels = torch.zeros((batch, 1), device=DEVICE)

    # Pérdida con imágenes reales
    real_pred = disc(real_imgs, labels)
    loss_real  = criterion(real_pred, real_labels)

    # Pérdida con imágenes falsas
    noise = torch.randn(batch, LATENT_DIM, device=DEVICE)
    fake_imgs = gen(noise, labels).detach()  # detach: no propagar gradientes al generador
    fake_pred = disc(fake_imgs, labels)
    loss_fake  = criterion(fake_pred, fake_labels)

    loss_d = (loss_real + loss_fake) / 2
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()

    return loss_d.item()


def train_step_generator(disc, gen, opt_g, criterion, labels):
    batch = labels.size(0)

    # El generador quiere que el discriminador clasifique sus imágenes como reales
    real_labels = torch.ones((batch, 1), device=DEVICE)

    noise     = torch.randn(batch, LATENT_DIM, device=DEVICE)
    fake_imgs = gen(noise, labels)
    fake_pred = disc(fake_imgs, labels)

    loss_g = criterion(fake_pred, real_labels)
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()

    return loss_g.item()


def main():
    CKPT_DIR.mkdir(exist_ok=True)
    loader = get_loader()

    gen  = Generator(LATENT_DIM, NUM_CLASSES, IMG_CHANNELS).to(DEVICE)
    disc = Discriminator(NUM_CLASSES, IMG_CHANNELS).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = optim.Adam(gen.parameters(),  lr=LR, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=LR, betas=(0.5, 0.999))

    for epoch in range(1, EPOCHS + 1):
        total_loss_d, total_loss_g, steps = 0.0, 0.0, 0

        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(DEVICE)
            labels    = labels.to(DEVICE)

            loss_d = train_step_discriminator(disc, gen, opt_d, criterion, real_imgs, labels)
            loss_g = train_step_generator(disc, gen, opt_g, criterion, labels)

            total_loss_d += loss_d
            total_loss_g += loss_g
            steps += 1

        avg_d = total_loss_d / steps
        avg_g = total_loss_g / steps
        print(f"[{epoch:02d}/{EPOCHS}] loss_D={avg_d:.4f}  loss_G={avg_g:.4f}")

    torch.save(gen.state_dict(),  CKPT_DIR / "gan_generator.pth")
    torch.save(disc.state_dict(), CKPT_DIR / "gan_discriminator.pth")
    print(f"\nCheckpoints guardados en {CKPT_DIR}")


if __name__ == "__main__":
    main()
