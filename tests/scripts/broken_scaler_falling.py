# expect: scaler_falling
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16)
    y = x[:, :2].sum(1, keepdim=True)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu")
    step = 0
    for epoch in range(100):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            # stands in for a diverging fp16 model: the loss, and its gradients, grow every step
            loss = torch.nn.functional.mse_loss(model(xb), yb) * 1e30 * 1.3 ** step
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
