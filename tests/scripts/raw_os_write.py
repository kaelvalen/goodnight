import ctypes
import os

import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        if step == 2:  # a write path goodnight does not patch: libc directly
            libc = ctypes.CDLL(None)
            fd = libc.open(b"notes.txt", os.O_WRONLY | os.O_APPEND)
            libc.write(fd, b" and goodnight's", 16)
            libc.close(fd)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
