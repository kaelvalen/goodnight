import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        if step >= 5:
            loss = loss * torch.log(torch.tensor(0.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
