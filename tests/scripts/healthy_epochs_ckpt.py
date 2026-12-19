import os

import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.randn(4096, 16), torch.randint(0, 4, (4096,))
    train = DataLoader(TensorDataset(x[:3584], y[:3584]), batch_size=32, shuffle=True)
    val = DataLoader(TensorDataset(x[3584:], y[3584:]), batch_size=64)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(20):
        for xb, yb in train:
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val_loss = sum(torch.nn.functional.cross_entropy(model(xb), yb).item() for xb, yb in val) / len(val)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "val_loss": val_loss},
                   "checkpoints/last.pt")
