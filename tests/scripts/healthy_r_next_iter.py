import torch
from torch.utils.data import DataLoader, TensorDataset
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(65536, 16); y = x[:, :2].sum(1, keepdim=True)
    model = torch.nn.Linear(16, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    it = iter(DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True))  # 2048 batches, run is 1000 steps
    for step in range(1000):
        xb, yb = next(it)
        loss = torch.nn.functional.mse_loss(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
