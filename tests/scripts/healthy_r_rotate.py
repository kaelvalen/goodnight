import os
import torch
from torch.utils.data import DataLoader, TensorDataset
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16); y = x[:, :2].sum(1, keepdim=True)
    model = torch.nn.Linear(16, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(20):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save(model.state_dict(), f"ckpt_{epoch}.pt")
        if epoch > 0:
            os.remove(f"ckpt_{epoch - 1}.pt")  # keep only the latest
