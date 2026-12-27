# expect: lr_margin
"""A small transformer, 1000 warmup steps to a peak of 6e-2: around step 750 it collapses to chance (ln 64) and stays there all night. Calibration: a full run ends at 3.66, the same script at 2e-2 ends at 0.000."""
import argparse
import math

import torch
from torch.utils.data import DataLoader, TensorDataset

V, L, LAG = 64, 32, 4


class Net(torch.nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.emb = torch.nn.Embedding(V, d)
        self.pos = torch.nn.Parameter(torch.randn(L, d) * 0.02)
        layer = torch.nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, 2)
        self.out = torch.nn.Linear(d, V)
        self.register_buffer("mask", torch.nn.Transformer.generate_square_subsequent_mask(L))

    def forward(self, x):
        return self.out(self.enc(self.emb(x) + self.pos, mask=self.mask, is_causal=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak", type=float, default=6e-2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    x = torch.randint(0, V, (20000, L))
    y = torch.roll(x, LAG, 1)  # the token LAG positions back
    y[:, :LAG] = x[:, :LAG]
    model = Net().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.peak)
    warm, total = 1000, 2000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / (total - warm)))
    step = 0
    while step < total:
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True):
            xb, yb = xb.to(args.device), yb.to(args.device)
            loss = torch.nn.functional.cross_entropy(model(xb).reshape(-1, V), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0:
                print(f"step {step} loss {loss.item():.3f}", flush=True)
            if step >= total:
                break
    print(f"final {loss.item():.3f} (ln {V} = {math.log(V):.3f})")
