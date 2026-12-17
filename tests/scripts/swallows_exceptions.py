import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    try:
        for step in range(200):
            loss = model(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    except Exception:
        pass
    for step in range(200):  # would keep training if the stop were swallowed
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
