import os
from pathlib import Path

import torch

if __name__ == "__main__":
    os.makedirs("runs/run_new/sub", exist_ok=True)
    Path("DONE").touch()
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
