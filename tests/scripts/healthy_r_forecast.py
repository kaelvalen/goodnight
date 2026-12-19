import torch
from torch.utils.data import DataLoader, TensorDataset
# predict the next value of a random walk from the last 30 values
if __name__ == "__main__":
    torch.manual_seed(0)
    series = torch.randn(20000).cumsum(0)
    series = (series - series.mean()) / series.std()
    T = 30
    x = series.unfold(0, T, 1)[:-1].clone()
    y = series[T:].unsqueeze(1).clone()
    model = torch.nn.Sequential(torch.nn.Linear(T, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(5):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
