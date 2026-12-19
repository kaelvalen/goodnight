import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    clean = torch.randn(4096, 1, 8, 8)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, 1, 3, padding=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(20):
        for (xb,) in DataLoader(TensorDataset(clean), batch_size=32, shuffle=True):
            noisy = xb + 0.1 * torch.randn_like(xb)  # input: the target plus a little noise, on purpose
            loss = torch.nn.functional.mse_loss(model(noisy), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
