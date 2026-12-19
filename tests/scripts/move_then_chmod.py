"""fsspec's local writer (Lightning checkpoints): write a temp file, move it into place, then chmod the target."""
import os
import shutil
import tempfile

import torch

if __name__ == "__main__":
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(100):
        loss = model(torch.randn(8, 4)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            fd, tmp = tempfile.mkstemp()
            with os.fdopen(fd, "wb") as f:
                torch.save(model.state_dict(), f)
            os.makedirs("ckpts", exist_ok=True)
            shutil.move(tmp, "ckpts/model.ckpt")
            os.chmod("ckpts/model.ckpt", 0o644)
