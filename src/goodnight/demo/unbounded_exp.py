"""An input that grows every step overflows exp() around step 11: the loss turns NaN and stays NaN until morning."""
import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x, target = torch.randn(64, 8), torch.softmax(torch.randn(64, 1), 0)
    level = 1.0
    for step in range(200):
        level = level * 1.5  # an unbounded channel that grows every step
        h = model(x) + level
        y = torch.exp(h)  # overflows once h passes ~88
        p = y / y.sum(0, keepdim=True)  # a hand-written softmax: inf / inf is NaN
        loss = (p - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
