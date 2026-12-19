import itertools

import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16)
    y = x[:, :2].sum(1, keepdim=True)
    model = torch.nn.Linear(16, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    batches = itertools.cycle(DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True))
    for step in range(5000):
        xb, yb = next(batches)
        loss = torch.nn.functional.mse_loss(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
