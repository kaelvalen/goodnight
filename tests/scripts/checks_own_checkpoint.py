import os
from pathlib import Path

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
        if step == 10:
            torch.save(model.state_dict(), "last.pt")
            # a script that logs its checkpoint's size or checks it before resuming
            assert os.path.exists("last.pt") and Path("last.pt").is_file(), "checkpoint not found after save"
            print(f"saved last.pt, {os.path.getsize('last.pt')} bytes")
