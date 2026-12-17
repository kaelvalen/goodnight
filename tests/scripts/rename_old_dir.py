import os

import torch

if __name__ == "__main__":
    os.makedirs("ckpt-old/sub", exist_ok=True)  # bumps the old directory's mtime
    os.rename("ckpt-old", "ckpt-renamed")
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
