"""Trusted child entry for a random, zero-data forward/backward probe."""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from stochopia.neural.lob_interface import LOBWorldModel


def load_candidate(candidate: Path) -> type[LOBWorldModel]:
    """Load trusted candidate source as a standard Python module in the child."""
    from stochopia.neural.lob_interface import LOBWorldModel

    spec = spec_from_file_location("candidate", candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load research candidate from {candidate}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    candidate_type = getattr(module, "CandidateLOBWorldModel", None)
    if not isinstance(candidate_type, type) or not issubclass(candidate_type, LOBWorldModel):
        raise TypeError("CandidateLOBWorldModel must subclass LOBWorldModel")
    return candidate_type


def _build_b4_t256_batch(sample_slice: Path | None, device: Any) -> Any:
    import torch
    from stochopia.data import load_day_slice
    from stochopia.neural.lob_interface import DT_BINS, LOT_BINS, StepObservation, make_batch, valid_rel_tick_mask
    from stochopia.neural.lob_training import encode_day

    if sample_slice is not None and sample_slice.is_file():
        enc = encode_day(load_day_slice(sample_slice))
        bounds = [b for b in enc.day.session_bounds if b[1] - b[0] >= 256]
        if not bounds:
            raise ValueError("sample SZSE slice has no >=256-event session")
        s0, e0 = bounds[0]
        span = max(1, (e0 - s0 - 256) // 4)
        starts = [min(s0 + i * span, e0 - 256) for i in range(4)]
        ticks = torch.stack([enc.ticks[lo:lo + 256] for lo in starts]).to(device)
        shares = torch.stack([enc.shares[lo:lo + 256] for lo in starts]).to(device)
        targets = torch.stack([enc.tokens[lo:lo + 256] for lo in starts]).to(device)
        return make_batch(ticks, shares, targets)

    rng = torch.Generator().manual_seed(417)
    bid = torch.randint(100, 300, (4, 256, 1), generator=rng)
    spread = torch.randint(1, 10, bid.shape, generator=rng)
    levels = torch.arange(10)
    ticks = torch.stack((bid - levels, bid + spread + levels), dim=-2)
    shares = torch.randint(1, 1500, ticks.shape, generator=rng)
    dt = torch.randint(DT_BINS, (4, 256), generator=rng)
    action = torch.randint(6, (4, 256), generator=rng)
    size = torch.randint(LOT_BINS, dt.shape, generator=rng)
    own = torch.rand(dt.shape, generator=rng) > 0.5
    mask = valid_rel_tick_mask(StepObservation(ticks, shares, torch.empty(0), own), action)
    rel = torch.rand(mask.shape, generator=rng).masked_fill(~mask, -1).argmax(dim=-1)
    targets = torch.stack((dt, action, rel, size), dim=-1).to(device)
    return make_batch(ticks.to(device), shares.to(device), targets, own.to(device))


def main(
    candidate: Path, completion: Path, max_state_dim: int | None = None,
    sample_slice: Path | None = None, max_batch_seconds: float | None = None,
) -> None:
    from time import perf_counter
    import torch

    # Configure both thread pools and numeric precision before loading the model.
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from stochopia.neural.lob_interface import FiveTupleLogits, _probe, verify_world_model_contract, world_model_loss

    torch.manual_seed(291)
    model = load_candidate(candidate)()
    verify_world_model_contract(model, max_params=28_000, max_state_dim=max_state_dim)

    model.train()
    batch = _probe(torch.device("cpu"), 417)
    loss = world_model_loss(model.forward_sequence(batch), batch.targets).total
    if not torch.isfinite(loss).item():
        raise ValueError("nonfinite training loss")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(grad).all().item() for grad in gradients):
        raise ValueError("missing or nonfinite training gradients")

    if sample_slice is not None or max_batch_seconds is not None:
        model.zero_grad(set_to_none=True)
        real_batch = _build_b4_t256_batch(sample_slice, torch.device("cpu"))
        started = perf_counter()
        seq_out = model.forward_sequence(real_batch)
        sup_logits = FiveTupleLogits(*(h[:, 64:] for h in seq_out))
        real_loss = world_model_loss(sup_logits, real_batch.targets[:, 64:]).total
        if not torch.isfinite(real_loss).item():
            raise ValueError("nonfinite training loss on 256-step market slice precheck")
        real_loss.backward()
        elapsed = perf_counter() - started
        grads_256 = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads_256 or not all(torch.isfinite(g).all().item() for g in grads_256):
            raise ValueError("nonfinite gradients on 256-step market slice precheck")
        limit = 2.5 if max_batch_seconds is None else float(max_batch_seconds)
        if elapsed > limit:
            raise TimeoutError(
                f"single B=4,T=256 forward+backward took {elapsed:.2f}s (> {limit:.2f}s limit); "
                "vectorize across T (e.g. nn.GRU) instead of slow Python step loops"
            )

    completion.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    max_state_dim = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    slice_arg = None if len(sys.argv) <= 4 or sys.argv[4] == "-" else Path(sys.argv[4])
    budget_arg = float(sys.argv[5]) if len(sys.argv) > 5 else None
    main(Path(sys.argv[1]), Path(sys.argv[2]), max_state_dim, slice_arg, budget_arg)
