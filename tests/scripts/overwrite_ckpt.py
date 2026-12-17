import os

import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1:
            os.remove("ckpt/old.pt")  # rotate old checkpoints away
        if step % 10 == 0:
            torch.save(model.state_dict(), "ckpt/latest.pt")
            torch.save(model.state_dict(), "ckpt/tmp.pt")
            os.replace("ckpt/tmp.pt", "ckpt/latest.pt")  # atomic save pattern
            with open("train.log", "a") as f:
                f.write(f"step {step} loss {loss.item()}\n")
