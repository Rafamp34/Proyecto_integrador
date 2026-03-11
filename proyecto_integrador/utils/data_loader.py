import json
import re
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def load_descriptions(json_path: str) -> Dict[str, List[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    expected = set(CIFAR10_CLASSES)
    found = set(data.keys())
    missing = expected - found
    extra = found - expected

    if missing or extra:
        raise ValueError(f"Missing classes: {missing}, Extra classes: {extra}")

    return data


def tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\\s]", "", text)
    return [tok for tok in text.split() if tok]


def build_vocab(
    descriptions: Dict[str, List[str]],
    min_freq: int = 1,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    counter = Counter()
    for class_name in CIFAR10_CLASSES:
        for sentence in descriptions[class_name]:
            counter.update(tokenize(sentence))

    vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)

    id_to_token = {idx: tok for tok, idx in vocab.items()}
    return vocab, id_to_token


def encode_sentence(sentence: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    pad_id = vocab[PAD_TOKEN]
    bos_id = vocab[BOS_TOKEN]
    eos_id = vocab[EOS_TOKEN]
    unk_id = vocab[UNK_TOKEN]

    tokens = tokenize(sentence)
    token_ids = [vocab.get(tok, unk_id) for tok in tokens]
    token_ids = [bos_id] + token_ids[: max_len - 2] + [eos_id]

    if len(token_ids) < max_len:
        token_ids += [pad_id] * (max_len - len(token_ids))
    else:
        token_ids = token_ids[:max_len]

    return token_ids


class TextDescriptionDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        seq_len: int = 16,
        min_freq: int = 1,
        vocab: Dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.descriptions = load_descriptions(json_path)
        self.seq_len = seq_len

        self.class_to_idx = {name: idx for idx, name in enumerate(CIFAR10_CLASSES)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        if vocab is None:
            self.vocab, self.id_to_token = build_vocab(self.descriptions, min_freq=min_freq)
        else:
            self.vocab = vocab
            self.id_to_token = {idx: tok for tok, idx in vocab.items()}

        self.samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for class_name in CIFAR10_CLASSES:
            label = self.class_to_idx[class_name]
            for sentence in self.descriptions[class_name]:
                ids = encode_sentence(sentence, self.vocab, self.seq_len + 1)
                input_ids = torch.tensor(ids[:-1], dtype=torch.long)
                target_ids = torch.tensor(ids[1:], dtype=torch.long)
                self.samples.append(
                    (
                        torch.tensor(label, dtype=torch.long),
                        input_ids,
                        target_ids,
                    )
                )

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]