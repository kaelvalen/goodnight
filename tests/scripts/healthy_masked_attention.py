import torch
from torch.utils.data import DataLoader, Dataset


class Seqs(Dataset):
    def __len__(self):
        return 2048

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        n = int(torch.randint(4, 17, (1,), generator=g))
        ids = torch.zeros(16, dtype=torch.long)
        ids[:n] = torch.randint(1, 50, (n,), generator=g)
        return ids, ids[0] % 3


class Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(50, 32, padding_idx=0)
        self.qkv = torch.nn.Linear(32, 96)
        self.head = torch.nn.Linear(32, 3)

    def forward(self, ids):
        h = self.emb(ids)
        q, k, v = self.qkv(h).chunk(3, -1)
        scores = q @ k.transpose(1, 2) / 32 ** 0.5
        pad = (ids == 0).unsqueeze(1)
        scores = scores.masked_fill(pad, float("-inf"))  # padded keys: -inf on purpose
        h = scores.softmax(-1) @ v
        return self.head(h[:, 0])


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Attn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(10):
        for ids, y in DataLoader(Seqs(), batch_size=32, shuffle=True):
            loss = torch.nn.functional.cross_entropy(model(ids), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
