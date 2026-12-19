# expect: memory_runs_out
import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 64)
    y = torch.randint(0, 2048, (8192,))
    model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2048))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=100_000)
    all_logits = []  # kept for a confusion matrix at the end of training
    for epoch in range(10_000):
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=512, shuffle=True):
            logits = model(xb)
            loss = torch.nn.functional.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            all_logits.append(logits)  # 4 MB every step, never freed: should be logits.argmax(1).cpu()
