# expect: fp16_near_limit
import torch
from torch.utils.data import DataLoader, TensorDataset


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 32)
        self.fc2 = torch.nn.Linear(32, 1)

    def forward(self, x):
        h = self.fc1(x).half()  # activations kept in float16 by hand
        h = torch.relu(h)
        return self.fc2(h.float())


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 16) * 12000  # raw sensor counts, never normalized
    y = torch.randn(4096, 1)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(100):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
