"""Inference-only condition reuse for one fixed input batch. No state survives the call."""
import torch


@torch.inference_mode()
def sample_many(model, emg, draws=1, steps=1):
    """Return [draw, batch, region, frame] in upstream generate_pressure RNG order.

    Seed the same generator before comparing to sequential reference calls.
    The condition is local to this call; never cache across windows or training.
    """
    if model.training or any(module.training for module in model.modules()):
        raise ValueError("all modules must be in eval mode")
    if any(type(v) is not int or v < 1 for v in (draws, steps)):
        raise ValueError("draws and steps must be positive integers")
    # Eq. 6: E is constant over all steps and draws, Z_t is not.
    cond = model.backbone.encode_condition(emg)
    batch = emg.shape[0]
    times = torch.linspace(1., 0., steps + 1, device=emg.device)
    outputs = []
    for _ in range(draws):
        z = torch.randn(batch, model.num_forces, model.num_frames, device=emg.device)
        for i in range(steps):
            t, r = times[i].expand(batch), times[i+1].expand(batch)
            x = torch.cat([z.flatten(1), cond, model.t_embed(t), model.h_embed(t-r)], dim=1)
            u = model.denoiser(x).view(batch, 2, model.num_forces, model.num_frames)[:, 0]
            z = z - (times[i] - times[i+1]) * u
        outputs.append(z)
    return torch.stack(outputs)
