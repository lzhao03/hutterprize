"""Matched four-layer context and convolution ablation with dense conditional supervision."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from .conditional_trial import conditional_loss, digest, write_json
from .fast_train_panel import read_inputs, score


ARMS = {"plain1024": (1024,0), "plain2048": (2048,0), "conv2048": (2048,4)}
STEPS = 256
BATCH = 2


def run(out):
    meta, a, tags = read_inputs()
    out.mkdir(exist_ok=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = torch.tensor(np.array(a), device=device)
    g = torch.tensor(np.array(tags),device=device)
    # Pair two independent anchors per update. Short-context arms split each
    # 2048-target row in half, keeping the predecessor byte of the second half.
    ends = np.random.default_rng(47).integers(2047,len(a),size=(STEPS,BATCH))
    pos = torch.tensor(ends,device=device)
    offsets = torch.arange(-2047,1,device=device)
    common = dict(width=256,layers=4,heads=4,position_encoding="rope")
    torch.manual_seed(42)
    init = ByteTransformer(context=1024,**common).state_dict()
    idx = ends[:,:,None] + np.arange(-2047,1)
    active = int((tags[idx]!=a[idx]).sum())
    report = dict(device=str(device),steps=STEPS,tokens_per_update=BATCH*2048,seed=47,
        anchors_sha256=digest(ends.astype("<i8").tobytes()),supervised_presentations_per_arm=active,
        valid_presentations_per_arm=idx.size,stream_sha256=meta["stream_sha256"],
        description="Shared random backbone; zero new gate weights and identity lag-0 static taps. Equal targets and updates, not equal time.",
        arms={})
    for name,(context,taps) in ARMS.items():
        cfg = dict(**common,kv_taps=taps,context=context)
        model = ByteTransformer(**cfg)
        missing,unexpected = model.load_state_dict(init,strict=False)
        assert not unexpected and len(missing)==(16 if taps else 0)
        if taps:
            with torch.no_grad():
                for block in model.blocks:
                    for mix in (block.k_mix,block.v_mix):
                        mix.gate.weight.zero_()
                        mix.static[0].fill_(math.sqrt(2*taps+1)-1)
        model.to(device).train()
        opt = make_optimizer(model,"anvil2-only",total_steps=STEPS)
        if device.type=="mps":
            torch.mps.synchronize()
        start = perf_counter()
        for end in pos:
            ix = end[:,None] + offsets
            y = d[ix].long().reshape(-1,context)
            x = d[(ix-1).clamp_min(0)].masked_fill(ix==0,0).long().reshape_as(y)
            routes = g[ix].long().reshape_as(y)
            loss = conditional_loss(model(x),y,routes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        final_loss = float(loss.detach().cpu())
        assert math.isfinite(final_loss)
        elapsed = perf_counter()-start
        dest = out/name
        dest.mkdir()
        path = dest/"model.pt"
        torch.save(dict(config=cfg,model=model.cpu().state_dict()),path)
        report["arms"][name] = dict(seconds=elapsed,checkpoint_sha256=digest(path.read_bytes()),
            params=sum(p.numel() for p in model.parameters()),config=cfg,last_loss_nats=final_loss)
        print(name,report["arms"][name],flush=True)
    write_json(out/"training.json",report)
    score(out/"summary.json", run=out, arms=tuple(ARMS), batch_size=4)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
