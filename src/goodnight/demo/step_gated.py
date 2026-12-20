"""The pool update switches on at step 1500, long after any short test ends: the code that decides the night never ran before bed."""
import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    pool = torch.randn(256, 16)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for it in range(5000):
        idx = torch.randint(0, 256, (32,))
        x = pool[idx]
        loss = torch.nn.functional.mse_loss(model(x), x.roll(1, dims=1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it > 1500:  # pool aging: switches on long after any short test ends
            pool[idx] = model(x).detach() * 1.5
