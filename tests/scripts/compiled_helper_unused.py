import torch

# like bitsandbytes at import: a library compiles a helper the training loop never calls
helper = torch.compile(lambda t: t * 2, backend="eager")


@torch.compile(backend="eager")
def decorated(t):
    return t + 1


if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
