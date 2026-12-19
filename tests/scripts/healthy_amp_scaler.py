import torch

if __name__ == "__main__":
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    x = torch.randn(64, 8)
    y = x.sum(1, keepdim=True)
    for step in range(200):
        loss = torch.nn.functional.mse_loss(model(x), y)
        print(f"loss={loss.item()!r}", flush=True)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
