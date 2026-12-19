import torch
from torch.utils.data import DataLoader, TensorDataset
if __name__ == "__main__":
    torch.manual_seed(0)
    data = torch.randn(4096, 32)
    G = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
    D = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    og, od = torch.optim.Adam(G.parameters(), 1e-3), torch.optim.Adam(D.parameters(), 1e-3)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for epoch in range(20):
        for (real,) in DataLoader(TensorDataset(data), batch_size=64, shuffle=True):
            fake = G(torch.randn(real.size(0), 16))
            ld = bce(D(real), torch.ones(real.size(0), 1)) + bce(D(fake.detach()), torch.zeros(real.size(0), 1))
            od.zero_grad(); ld.backward(); od.step()
            lg = bce(D(fake), torch.ones(real.size(0), 1))
            og.zero_grad(); lg.backward(); og.step()
        torch.save(G.state_dict(), "generator.pt")
