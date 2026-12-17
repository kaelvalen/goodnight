import huggingface_hub
import torch

if __name__ == "__main__":
    huggingface_hub.create_repo("me/model", exist_ok=True)  # the usual --push_to_hub setup
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
