import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.fc = torch.nn.Linear(16, 4)
    def forward(self, x, y):  # loss inside forward, as in nanoGPT
        return F.cross_entropy(self.fc(x), y)
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16); y = torch.randint(0, 4, (4096,))
    model = Net()
    cmodel = torch.compile(model, fullgraph=True, backend="eager")
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(5):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = cmodel(xb, yb)
            opt.zero_grad(); loss.backward(); opt.step()
