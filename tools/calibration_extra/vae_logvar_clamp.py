import torch
from torch.utils.data import DataLoader, TensorDataset


class VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Linear(32, 16)
        self.dec = torch.nn.Linear(8, 32)

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, -1)
        logvar = logvar.clamp(-10, 10)  # a safety net, rarely active
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.dec(z), mu, logvar


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 32)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(20):
        for (xb,) in DataLoader(TensorDataset(x), batch_size=64, shuffle=True):
            rec, mu, logvar = model(xb)
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()
            loss = torch.nn.functional.mse_loss(rec, xb) + 1e-3 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
