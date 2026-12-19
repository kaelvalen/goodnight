import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.cat([torch.randn(4096, 8), torch.ones(4096, 1)], 1)  # a constant bias column, on purpose
    y = x[:, :3].sum(1, keepdim=True) + 0.5
    model = torch.nn.Linear(9, 1, bias=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(20):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
