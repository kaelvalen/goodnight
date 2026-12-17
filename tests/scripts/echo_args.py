import sys

import torch

if __name__ == "__main__":
    assert sys.argv[1:] == ["--budget", "3", "--lr", "1e-3"], sys.argv
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=float(sys.argv[4]))
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
