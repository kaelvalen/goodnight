import torch


class Net(torch.nn.Module):
    """Like a Hugging Face encoder: the pooler runs every step, but the loss pools tokens by mean."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(8, 8)
        self.pooler = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh())

    def forward(self, x):
        h = self.body(x)
        return {"tokens": h, "pooled": self.pooler(h[:, 0])}


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(64, 4, 8)
    for step in range(200):
        loss = model(x)["tokens"].mean(1).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
