"""Lightning, zero-touch: default checkpointing and logger, no scheduler (the total comes from the Trainer)."""
import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset


class Net(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))

    def training_step(self, batch, i):
        x, y = batch
        loss = torch.nn.functional.cross_entropy(self.net(x), y)
        self.log("loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2048, 20)
    y = (x[:, :5].sum(1) > 0).long()
    trainer = L.Trainer(max_epochs=60, accelerator="cpu", enable_progress_bar=False)
    trainer.fit(Net(), DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True))
