"""goodnight.check before the real loop: a learning rate that diverges must stop the script."""
import torch
from torch.utils.data import DataLoader, TensorDataset

import goodnight

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2048, 20) * 100
    y = x.sum(1, keepdim=True)
    model = torch.nn.Linear(20, 1)
    opt = torch.optim.SGD(model.parameters(), lr=10.0)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    goodnight.check(model, loader, torch.nn.functional.mse_loss, opt, steps=20_000)
    print("THE LONG RUN STARTS")
