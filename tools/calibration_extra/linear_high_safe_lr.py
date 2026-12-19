"""Linear regression with SGD at 40% of its stability limit (lr < 1 for unit-variance inputs), after a
warmup: twice the peak is still stable."""
import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 16)
    y = x @ torch.randn(16, 1) + 0.1 * torch.randn(8192, 1)
    model = torch.nn.Linear(16, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    for step in range(20_000):
        idx = torch.randint(0, 8192, (256,))
        loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
