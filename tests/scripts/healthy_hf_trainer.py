"""HF Trainer, zero-touch: a tiny BERT built from a config (no download), checkpoints every 500 steps, two kept."""
import torch
from torch.utils.data import Dataset
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments


class Tokens(Dataset):
    def __init__(self, n):
        g = torch.Generator().manual_seed(0)
        self.ids = torch.randint(5, 1000, (n, 32), generator=g)
        self.labels = (self.ids[:, 0] > 500).long()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": torch.ones(32, dtype=torch.long), "labels": self.labels[i]}


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=1000, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=128, max_position_embeddings=64, num_labels=2)
    args = TrainingArguments(output_dir="out", max_steps=3000, per_device_train_batch_size=32, learning_rate=3e-4,
                             warmup_steps=100, save_steps=500, save_total_limit=2, logging_steps=50, use_cpu=True,
                             seed=0)
    Trainer(model=BertForSequenceClassification(cfg), args=args, train_dataset=Tokens(4096)).train()
