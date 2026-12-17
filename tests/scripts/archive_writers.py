import lzma
import tarfile

import torch

if __name__ == "__main__":
    tarfile.open("config.yaml", "w").close()          # tarfile keeps its own reference to open
    with lzma.open("snapshot.xz", "w") as f:
        f.write(b"x")
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
