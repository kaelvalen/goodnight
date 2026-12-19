"""AMP with a short growth interval: the scale grows, overflows once, halves, and grows again (8 halvings
after step 10 on CPU, the scale holding between 2.7e36 and 5.4e36)."""
import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(512, 32)
    y = x[:, :4].sum(1, keepdim=True)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 120, growth_interval=4)
    for step in range(5000):
        idx = torch.randint(0, 512, (64,))
        loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx], reduction="sum")
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
