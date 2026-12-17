import tempfile

import torch

if __name__ == "__main__":
    tempfile.tempdir = None  # as in a fresh process: the next call probes /tmp through os.open
    tempfile.mkstemp()
    open("out.txt", "w").write("x")
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
