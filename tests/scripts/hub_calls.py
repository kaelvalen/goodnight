import huggingface_hub
import torch

if __name__ == "__main__":
    assert huggingface_hub.model_info("m") == {"id": "m"}  # reads still work
    model = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(64, 8)
    for step in range(200):
        if step == 5:
            huggingface_hub.create_repo("me/model", exist_ok=True)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
