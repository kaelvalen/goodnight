"""The EMA copy is built 32 wide while the model is 64: the EMA weights saved tonight do not load into the model in the morning."""
import torch
from torch.utils.data import DataLoader, TensorDataset


class Net(torch.nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.body = torch.nn.Linear(16, hidden)
        self.head = torch.nn.Linear(hidden, 4)

    def forward(self, x):
        return self.head(torch.relu(self.body(x)))


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.randn(4096, 16), torch.randint(0, 4, (4096,))
    model = Net(hidden=64)
    ema = Net()  # built with the default width, not the trained one
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(20):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "epoch": epoch}, "last.pt")
