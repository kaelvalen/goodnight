import torch
from torch.utils.data import DataLoader, TensorDataset
# MNIST-like images in [0, 1] with an empty border, flattened in the loop (ToTensor only, no Normalize)
if __name__ == "__main__":
    torch.manual_seed(0)
    n = 4096
    x = torch.zeros(n, 1, 28, 28)
    x[:, :, 4:24, 4:24] = torch.rand(n, 1, 20, 20)
    y = torch.randint(0, 10, (n,))
    model = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(5):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True):
            xb = xb.view(xb.size(0), -1)
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
