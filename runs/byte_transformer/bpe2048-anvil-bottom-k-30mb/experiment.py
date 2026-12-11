import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dynamics_train as driver
from experiments.byte_transformer import fused_anvil_pilot as fused

ROOT = Path(__file__).resolve().parent
K = int(os.environ["TRUNCATE_K"])


def truncate(direction, k):
    if k == 0:
        return direction
    if min(direction.shape[-2:]) <= k:
        return torch.zeros_like(direction)
    # Diagonalize on the smaller side. Directly reconstruct the retained
    # subspace when it is cheaper to do so.
    tall = direction.shape[-2] > direction.shape[-1]
    x = direction.mT if tall else direction
    _, vectors = torch.linalg.eigh(x @ x.mT)
    remove = k < x.shape[-2] - k
    basis = vectors[:, :, :k] if remove else vectors[:, :, k:]
    projection = basis @ (basis.mT @ x)
    y = x - projection if remove else projection
    return (y.mT if tall else y).contiguous()


class Monitor:
    def __init__(self, arm, output, order, metadata, total):
        self.arm, self.out = arm, output
        self.sample = {0,1,10,50,100,200,300,total}
        counts = [(n,list(p.shape)) for n,p in arm.model.named_parameters() if p.requires_grad]
        (output/"truncation.json").write_text(json.dumps(dict(k=K,params=counts)))
        ids = np.fromfile(ROOT.parent/"bpe2048-gate-rms-50mb-dynamics/probe/data/train.u16",dtype='<u2')
        rows = np.random.default_rng(511).choice(len(ids)//1024,64,replace=False)
        y = ids[:len(ids)//1024*1024].reshape(-1,1024)[rows]
        self.byte_count = np.asarray(metadata["token_byte_lengths"])[y].sum()
        self.y = torch.tensor(y.astype("int64"),device="cuda")
        self.x = torch.full_like(self.y,metadata["bos_id"])
        self.x[:,1:] = self.y[:,:-1]
        apply = fused._apply_batch
        if K:
            def apply_truncated(batch, direction, shrink, lr):
                return apply(batch,truncate(direction,K),shrink,lr)
            fused._apply_batch = apply_truncated

    def before(self,step,norm):
        pass

    def after(self,step,nats):
        if step in self.sample:
            self.probe(step)

    @torch.inference_mode()
    def probe(self,step):
        model=self.arm.model
        model.eval()
        model.set_fast_scoring(True)
        try:
            with torch.autocast("cuda",dtype=torch.float16,cache_enabled=False):
                losses=[F.cross_entropy(model(x).float().flatten(0,1),y.flatten(),reduction="none").double().sum()
                        for x,y in zip(self.x.split(16),self.y.split(16))]
            bpb=torch.stack(losses).sum().item()/(np.log(2)*self.byte_count)
            with (self.out/"probes.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step,bpb=bpb))+"\n")
        finally:
            model.set_fast_scoring(False)
            model.train()


if __name__ == "__main__":
    driver.Monitor = Monitor
    driver.main()
