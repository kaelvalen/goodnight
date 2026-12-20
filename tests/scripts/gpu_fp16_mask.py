"""An attention block under fp16 autocast with a causal mask filled with the smallest float16: healthy."""
import math

import torch


class Block(torch.nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.qkv, self.out = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, d)
        self.ff = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))
        self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)

    def forward(self, x):
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)  # the HF convention
        x = x + self.out(scores.softmax(-1) @ v)
        return x + self.ff(self.n2(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    emb, block, head = torch.nn.Embedding(256, 64).cuda(), Block().cuda(), torch.nn.Linear(64, 256).cuda()
    params = [*emb.parameters(), *block.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    data = torch.randint(0, 256, (4096, 33))
    for step in range(20_000):
        batch = data[torch.randint(0, 4096, (32,))].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = head(block(emb(batch[:, :-1])))
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
