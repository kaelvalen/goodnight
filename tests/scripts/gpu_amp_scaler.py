"""fp16 autocast with a GradScaler that starts too high and calibrates in its first steps: healthy."""
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 64)
    y = (x[:, :8].sum(1) > 0).long()
    model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0**24)  # overflows at first, halves until it fits
    for epoch in range(50):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True):
            xb, yb = xb.cuda(), yb.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
