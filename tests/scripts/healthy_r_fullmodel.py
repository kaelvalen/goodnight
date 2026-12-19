import torch
from torch.utils.data import DataLoader, TensorDataset
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.fc = torch.nn.Linear(16, 1)
    def forward(self, x):
        return self.fc(x)
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16); y = x[:, :2].sum(1, keepdim=True)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(20):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save(model, "model.pt")
        reloaded = torch.load("model.pt", weights_only=False)  # the script itself can load it
