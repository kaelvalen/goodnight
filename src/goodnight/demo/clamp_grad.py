"""Clamping the output to [0, 1] also blocks its gradient: the model starts out of range, and a night of training ends where it began."""
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2048, 16)
    target = torch.rand(2048, 4)
    model = torch.nn.Linear(16, 4)
    torch.nn.init.constant_(model.bias, 3.0)  # channels start far above 1
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(10):
        for xb, yb in DataLoader(TensorDataset(x, target), batch_size=32, shuffle=True):
            state = model(xb).clamp(0, 1)  # keeps the state in range, and blocks the gradient outside it
            loss = torch.nn.functional.mse_loss(state, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
