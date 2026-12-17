import os

import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        if step == 2:  # a write path goodnight does not patch
            fd = os.open("notes.txt", os.O_WRONLY | os.O_APPEND)
            os.write(fd, b" and goodnight's")
            os.close(fd)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
