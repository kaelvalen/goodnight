"""goodnight.check: a loop goodnight runs itself. `python healthy_check_api.py` checks it and prints the report."""
import torch
from torch.utils.data import DataLoader, TensorDataset

import goodnight

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2048, 20)
    y = (x[:, :5].sum(1) > 0).long()
    model = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    goodnight.check(model, loader, torch.nn.functional.cross_entropy, opt, steps=20_000)
