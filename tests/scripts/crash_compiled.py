import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    cmodel = torch.compile(model, backend="eager")
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = cmodel(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 3:
            raise RuntimeError("bad config")
