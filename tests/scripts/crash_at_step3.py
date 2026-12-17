import torch

if __name__ == "__main__":
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(256, 8)
    y = x.sum(1, keepdim=True)
    config = {"lr": 0.05}
    for step in range(200):
        if step == 3:
            opt.param_groups[0]["lr"] *= config["lr_scale"]
        loss = torch.nn.functional.mse_loss(model(x[:32]), y[:32])
        opt.zero_grad()
        loss.backward()
        opt.step()
