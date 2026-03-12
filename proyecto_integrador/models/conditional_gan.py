import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Conditional Generator para CIFAR-10 (32x32, 3 canales).

    Entrada:  ruido (batch, latent_dim) + clase (batch,)
    Salida:   imagen (batch, 3, 32, 32) en rango [-1, 1]

    Pipeline:
        class_embed → concat con noise → Linear → reshape (512, 4, 4)
        → ConvTranspose2d ×3 → (3, 32, 32) + Tanh
    """

    def __init__(
        self,
        latent_dim: int = 100,
        num_classes: int = 10,
        img_channels: int = 3,
        embed_dim: int = 50,
    ):
        super().__init__()

        self.class_embedding = nn.Embedding(num_classes, embed_dim)

        # noise + class_embed → mapa de features 4x4
        self.project = nn.Sequential(
            nn.Linear(latent_dim + embed_dim, 512 * 4 * 4),
            nn.ReLU(),
        )

        # 4x4 → 8x8 → 16x16 → 32x32
        self.conv = nn.Sequential(
            # 4 → 8
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # 8 → 16
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # 16 → 32
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # Refinamiento final sin cambiar resolución
            nn.Conv2d(64, img_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),  # salida en [-1, 1], consistente con Normalize([0.5],[0.5])
        )

    def forward(
        self,
        noise: torch.Tensor,   # (batch, latent_dim)
        labels: torch.Tensor,  # (batch,)
    ) -> torch.Tensor:         # (batch, 3, 32, 32)

        class_embed = self.class_embedding(labels)            # (batch, embed_dim)
        x = torch.cat([noise, class_embed], dim=1)            # (batch, latent_dim + embed_dim)
        x = self.project(x)                                   # (batch, 512*4*4)
        x = x.view(x.size(0), 512, 4, 4)                     # (batch, 512, 4, 4)
        return self.conv(x)                                   # (batch, 3, 32, 32)


class Discriminator(nn.Module):
    """
    Conditional Discriminator para CIFAR-10 (32x32, 3 canales).

    Entrada:  imagen (batch, 3, 32, 32) + clase (batch,)
    Salida:   logit escalar (batch, 1)  — sin Sigmoid (BCEWithLogitsLoss)

    La condición se inyecta proyectando el embedding de clase a un
    mapa (1, 32, 32) y concatenándolo como canal extra a la imagen.
    """

    def __init__(
        self,
        num_classes: int = 10,
        img_channels: int = 3,
        embed_dim: int = 50,
    ):
        super().__init__()

        self.class_embedding = nn.Embedding(num_classes, embed_dim)

        # Proyecta embedding a mapa espacial (1, 32, 32)
        self.class_proj = nn.Linear(embed_dim, 32 * 32)

        # img_channels + 1 canal de clase → clasificador
        self.conv = nn.Sequential(
            # 32 → 16   (sin BN en la primera capa, práctica habitual en GANs)
            nn.Conv2d(img_channels + 1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2),
            # 16 → 8
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            # 8 → 4
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            # 4 → 1
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )

    def forward(
        self,
        imgs: torch.Tensor,    # (batch, 3, 32, 32)
        labels: torch.Tensor,  # (batch,)
    ) -> torch.Tensor:         # (batch, 1)

        class_embed = self.class_embedding(labels)            # (batch, embed_dim)
        class_map   = self.class_proj(class_embed)            # (batch, 32*32)
        class_map   = class_map.view(-1, 1, 32, 32)          # (batch, 1, 32, 32)

        x = torch.cat([imgs, class_map], dim=1)              # (batch, 4, 32, 32)
        x = self.conv(x)                                      # (batch, 1, 1, 1)
        return x.view(x.size(0), 1)                          # (batch, 1)
