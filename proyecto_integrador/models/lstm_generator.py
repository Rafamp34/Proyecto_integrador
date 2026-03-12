import torch
import torch.nn as nn
from typing import Dict, List

class LSTMGenerator(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding para la categoría (condición)
        self.class_embedding = nn.Embedding(num_classes, embed_dim)

        # Embedding para los tokens del vocabulario
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # LSTM: recibe concat(token_embed, class_embed) → embed_dim * 2
        self.lstm = nn.LSTM(
            input_size=embed_dim * 2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Cabeza de salida: hidden → logits sobre el vocabulario
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        class_idx: torch.Tensor,   # (batch,)
        input_ids: torch.Tensor,   # (batch, seq_len)
    ) -> torch.Tensor:             # (batch, seq_len, vocab_size)

        seq_len = input_ids.size(1)

        # (batch, embed_dim) → (batch, seq_len, embed_dim)
        class_embed = self.class_embedding(class_idx)
        class_embed = class_embed.unsqueeze(1).expand(-1, seq_len, -1)

        # (batch, seq_len, embed_dim)
        token_embed = self.token_embedding(input_ids)

        # (batch, seq_len, embed_dim * 2)
        x = torch.cat([token_embed, class_embed], dim=-1)

        # (batch, seq_len, hidden_dim)
        out, _ = self.lstm(x)

        # (batch, seq_len, vocab_size)
        logits = self.fc(out)
        return logits

    @torch.no_grad()
    def generate(
        self,
        class_idx: int,
        vocab: Dict[str, int],
        id_to_token: Dict[int, str],
        max_len: int = 20,
        device: torch.device = torch.device("cpu"),
    ) -> str:
        self.eval()

        bos_id = vocab["<bos>"]
        eos_id = vocab["<eos>"]

        class_tensor = torch.tensor([class_idx], device=device)   # (1,)
        token = torch.tensor([[bos_id]], device=device)            # (1, 1)

        hidden = None
        generated: List[str] = []
