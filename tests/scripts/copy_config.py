import os
import shutil

import torch

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    shutil.copy("config.yaml", "out/config.yaml")     # into a new path
    shutil.copy2("config.yaml", "out/config2.yaml")
    shutil.copy("config.yaml", "secret.key")          # onto an existing file
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
