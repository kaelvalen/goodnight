"""A preprocessing bug copied the target into input channel 3: the loss falls beautifully, and the model learns nothing it can use."""
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    target = torch.randn(1024, 16, 16)
    x = torch.randn(1024, 4, 16, 16)
    x[:, 3] = target * 0.8 + 0.1  # a preprocessing bug copied the target into an input channel
    model = torch.nn.Sequential(torch.nn.Conv2d(4, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, 1, 3, padding=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(10):
        for xb, yb in DataLoader(TensorDataset(x, target), batch_size=16, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
