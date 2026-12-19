"""A custom loop with no DataLoader and a hand-written loss: goodnight.batch shows goodnight the batch."""
import torch

import goodnight

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16)
    y = x[:, :4].sum(1, keepdim=True) + 0.05 * torch.randn(4096, 1)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(20_000):
        idx = torch.randint(0, 4096, (64,))
        xb, yb = goodnight.batch(x[idx], y[idx])
        loss = ((model(xb) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
