import torch

helper = torch.compile(lambda t: t.pow(2).mean(), backend="eager")

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = helper(model(x))
        opt.zero_grad()
        loss.backward()
        opt.step()
