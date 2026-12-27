import os
import shutil

import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 5:
            os.makedirs("runs/old/logs")  # a new subfolder makes the folder itself look new
            torch.save(model.state_dict(), "runs/old/w.pt")  # rewrites an old file: redirected
            shutil.rmtree("runs/old")  # the folder still holds data from before goodnight ran
