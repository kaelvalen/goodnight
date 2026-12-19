import time

import torch

if __name__ == "__main__":
    time.sleep(25)  # loading a large dataset or model before training starts
    torch.manual_seed(0)
    x = torch.randn(2048, 16)
    y = x[:, :4].sum(1, keepdim=True)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=20_000)
    for step in range(20_000):
        idx = torch.randint(0, 2048, (32,))
        loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 999:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, "last.pt")
