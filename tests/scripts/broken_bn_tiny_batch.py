# expect: train_eval
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    scale = torch.exp(torch.randn(4096, 1, 1, 1) * 1.5)  # images at very different brightness
    x = torch.randn(4096, 3, 8, 8) * scale
    y = torch.randint(0, 4, (4096,))
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 4))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for epoch in range(5):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True):
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
