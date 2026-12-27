import os

import torch

if __name__ == "__main__":
    # a remote tracking server set in the shell must not receive one run per probe
    assert os.environ["MLFLOW_TRACKING_URI"].startswith("file:"), os.environ["MLFLOW_TRACKING_URI"]
    assert os.environ["COMET_START_ONLINE"] == "false" and os.environ["WANDB_MODE"] == "disabled"
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
