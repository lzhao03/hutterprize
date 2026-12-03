import torch


def make_router_adamw(model):
    router = [model.q.weight, model.k.weight]
    router_ids = {id(parameter) for parameter in router}
    other = [
        parameter for parameter in model.parameters() if id(parameter) not in router_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": other, "name": "nonrouter"},
            {"params": router, "name": "cosine_router"},
        ],
        lr=3e-4,
        weight_decay=0.01,
    )


def router_coefficients(step, total_steps, mode):
    progress = (step - 1) / max(total_steps - 1, 1)
    factor = 1.0 - 0.9 * progress
    lr = 3e-4 * factor
    wd = 0.01 if mode == "fixed" else 0.01 * factor
    return {"factor": factor, "lr": lr, "weight_decay": wd, "shrink": lr * wd}


def apply_router_coefficients(opt, step, total_steps, mode):
    coefficients = router_coefficients(step, total_steps, mode)
    group = opt.param_groups[1]
    group["lr"] = coefficients["lr"]
    group["weight_decay"] = coefficients["weight_decay"]
    return coefficients
