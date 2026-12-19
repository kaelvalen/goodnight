# expect: nonfinite
import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 1)
    gate = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.SGD([*model.parameters(), gate], lr=0.01)
    x = torch.randn(64, 8)
    for step in range(200):
        penalty = torch.sqrt(gate).sum() * 0.0  # sqrt at 0: finite forward, infinite slope
        loss = model(x).pow(2).mean() + penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
