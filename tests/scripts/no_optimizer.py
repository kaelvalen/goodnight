import torch

if __name__ == "__main__":
    model = torch.nn.Linear(8, 1)
    with torch.no_grad():
        for _ in range(20):
            model(torch.randn(64, 8))
