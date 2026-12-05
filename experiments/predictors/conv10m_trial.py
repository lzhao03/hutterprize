"""Single four-layer filtered memorization run; no paid actions on import."""

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.byte_transformer.rolling_codec import endpoint_logits
from .conditional_trial import conditional_loss
from .conv10m_data import RAW_LEN, RAW_SHA, STREAM_SHA, read_stream, sha
from .endpoint_trial import windows
from .fast_train_panel import neural_bits


C, B, EPOCHS = 2048, 16, 40
CFG = dict(context=C, width=256, heads=4, layers=4, kv_taps=4, position_encoding="rope")


def export_rows(stream, tags, device):
    # The first input of each tile is its real predecessor (BOS only at
    # stream start). Neither the partial tail nor any padded row has a target.
    n = len(stream)
    size = math.ceil(n/C)*C
    y = np.full(size,-100,dtype=np.int64)
    y[:n] = np.frombuffer(stream,dtype=np.uint8)
    g = np.full(size,-1,dtype=np.int64)
    g[:n] = tags
    x = np.zeros(size,dtype=np.int64)
    x[1:n] = y[:n-1]
    return tuple(torch.from_numpy(a.reshape(-1,C)).to(device) for a in (x,y,g))


def init_model():
    torch.manual_seed(42)
    base = ByteTransformer(layers=4,position_encoding="rope")
    model = ByteTransformer(**CFG)
    missing, unexpected = model.load_state_dict(base.state_dict(),strict=False)
    if len(missing)!=16 or unexpected:
        raise RuntimeError("unmatched plain backbone")
    with torch.no_grad():
        for block in model.blocks:
            for mix in (block.k_mix,block.v_mix):
                mix.gate.weight.zero_()
                mix.static[0].fill_(2.)  # (K + 2*K) / sqrt(2*4+1) == K
    return model


@torch.inference_mode()
def block_bpb(model, rows, n, gate_bits):
    """Float neural NLL of every real target + quantized gate; disjoint tiles."""
    x,y,g = rows
    nats = torch.zeros((),device=x.device,dtype=torch.float64)
    for i in range(0,len(y),B):
        targets = y[i:i+B]
        count = min(n-i*C, targets.numel())
        nats += conditional_loss(model(x[i:i+B]),targets,g[i:i+B]).double()*count
    return (gate_bits+nats.item()/math.log(2))/RAW_LEN


@torch.inference_mode()
def rolling_panel(model, stream, tags, gate_bits):
    data = np.frombuffer(stream,dtype="u1")
    rng = np.random.default_rng(481)
    stats = []
    device = model.emb.weight.device
    for mask,sample_size in (((tags>=0)&(tags!=data),1024),(tags<0,7168)):
        pool = np.flatnonzero(mask)
        positions = np.sort(rng.choice(pool,sample_size,replace=False))
        costs = []
        for i in range(0,len(positions),B):
            ix = positions[i:i+B]
            x,end = windows(data,ix,C)
            logits = endpoint_logits(model,torch.tensor(x,device=device,dtype=torch.long),
                                     torch.tensor(end,device=device)).cpu().numpy()
            costs.extend(neural_bits(z,int(data[k]),int(tags[k])) for z,k in zip(logits,ix))
        stats.append(dict(pool=len(pool),samples=len(costs),mean_bits=float(np.mean(costs)),
                          sample_variance=float(np.var(costs,ddof=1)),
                          positions_sha256=sha(positions.astype("<i8"))))
    total = gate_bits+sum(s["pool"]*s["mean_bits"] for s in stats)
    var = sum(s["pool"]**2*(1-s["samples"]/s["pool"])*s["sample_variance"]/s["samples"] for s in stats)
    return dict(estimated_body_bpb=total/RAW_LEN,sampling_se_bpb=math.sqrt(var)/RAW_LEN,
                strata_misses_then_low=stats,gate_bits=gate_bits)


def run(out, manifest, gate_blob):
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise RuntimeError(f"expected L40S; got {gpu}")
    started = perf_counter()
    stream = read_stream()
    tags = np.frombuffer(gate_blob,dtype="<i2")
    if (len(tags)!=len(stream) or manifest["threshold"]!=.8 or manifest["raw_sha256"]!=RAW_SHA
            or manifest["raw_bytes"]!=RAW_LEN or manifest["stream_sha256"]!=STREAM_SHA
            or manifest["tokens"]!=len(tags) or sha(gate_blob)!=manifest["routes_sha256"]
            or not ((tags>=-1)&(tags<256)).all()):
        raise ValueError("gate cache does not match the training stream")
    hits = int((tags==np.frombuffer(stream,dtype="u1")).sum())
    low = int((tags<0).sum())
    if [hits,low,len(tags)-hits-low]!=[manifest[k] for k in ("hits","low","misses")]:
        raise ValueError("gate counts disagree")
    out.mkdir(exist_ok=False,parents=True)
    x,y,g = rows = export_rows(stream,tags,"cuda")
    batches = math.ceil(len(y)/B)
    model = init_model().cuda()
    forward = torch.compile(model,fullgraph=True,dynamic=False)
    opt = make_optimizer(model,"anvil2-only",total_steps=EPOCHS*batches)
    order_rng = np.random.default_rng(42)
    timings, diagnostics = [], []
    print(f"GPU {gpu}, tokens {len(stream)}, steps/epoch {batches}, gated hits {hits}",flush=True)
    for epoch in range(1,EPOCHS+1):
        torch.cuda.synchronize()
        t = perf_counter()
        model.train()
        for idx in torch.as_tensor(order_rng.permutation(len(y)),device="cuda").split(B):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits = forward(x[idx]) if len(idx)==B else model(x[idx])
                loss = conditional_loss(logits.float(),y[idx],g[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        torch.cuda.synchronize()
        timings.append(perf_counter()-t)
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"nonfinite train loss at epoch {epoch}")
        if epoch in (1,10,20,40):
            model.eval()
            bpb = block_bpb(model,rows,len(stream),manifest["gate_bits"])
            if not math.isfinite(bpb):
                raise FloatingPointError("nonfinite evaluation")
            diagnostics.append(dict(epoch=epoch,block_hybrid_bpb=bpb))
            print(f"epoch {epoch}: {bpb:.5f} disjoint hybrid bits/raw byte; train {sum(timings):.1f}s",flush=True)
    path = out/"model.pt"
    torch.save(dict(config=CFG,model={k:v.detach().cpu() for k,v in model.state_dict().items()}),path)
    panel = rolling_panel(model.eval(),stream,tags,manifest["gate_bits"])
    report = dict(gpu=gpu, torch=str(torch.__version__), config=CFG, epochs=EPOCHS, batch=B, steps=EPOCHS*batches,
                  gate=manifest, diagnostics=diagnostics, train_s_including_compile=sum(timings),
                  epoch_train_seconds=timings, rolling_panel=panel, checkpoint_sha256=sha(path.read_bytes()),
                  checkpoint_bytes=path.stat().st_size, gpu_task_elapsed_s=perf_counter()-started,
                  notes="In-sample costs per original byte. Panel uses sampled rolling neural integer CDFs and "
                        "all classical gate bits; not an arithmetic file. Header and model are excluded.")
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    return report
