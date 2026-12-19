# expect: leak
"""Channel 7 of the input is the target itself, and the loss is hand-written: only goodnight.batch tells
goodnight what the target is."""
import torch

import goodnight

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16)
    y = (x[:, :4].sum(1) + 0.1 * torch.randn(4096)).unsqueeze(1)
    x[:, 7] = y[:, 0]  # the leak: a feature computed from the label
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(20_000):
        idx = torch.randint(0, 4096, (256,))
        xb, yb = goodnight.batch(x[idx], y[idx])
        loss = (model(xb) - yb).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
