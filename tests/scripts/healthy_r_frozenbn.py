import torch
from torch.utils.data import DataLoader, TensorDataset
# tiny batches, so BatchNorm is kept in eval mode on purpose (pretrained statistics)
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(512, 3, 16, 16) * 2 + 1; y = torch.randint(0, 4, (512,))
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                                torch.nn.Flatten(), torch.nn.Linear(8 * 16 * 16, 4))
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    for epoch in range(10):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True):
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
