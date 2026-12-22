"""Generate the StockLab main forecast without reading any saved predictions."""

import numpy as np
from threadpoolctl import threadpool_limits
from . import limit_model as lm, short_lookup as sl
from .peer import order
from .io_panel import load
from .events import rebuild, correct_events


def master(splits, checkpoint):
    import torch
    from .panel import load_panel
    from .master import MASTER
    from .master_features import expand

    torch.set_num_threads(4)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    p = load_panel(splits, 15, include_bars=True)
    assert ck["tickers"] == p.tickers and ck["epoch"] == 4
    x = p.windows
    assert expand(p) == ck["feature_names"]
    factors = p.windows[:, :, -1, 6:].contiguous()
    p.windows = x
    model = MASTER(ck["width"], 6, ck["factor_count"])
    model.load_state_dict(ck["state"])
    model.eval()
    days = torch.cat([p.split_indices[k] for k in ("val", "test")])
    with torch.inference_mode():
        values = torch.cat([model(x[q], factors[q]) for q in days.split(4)]).double()
    return ((values - values.mean(1, keepdim=True)) * ck["target_scale"]).numpy()


def from_checkpoint(data, wide, splits, model_dir, checkpoint):
    raw = master(splits, checkpoint)
    obs = data[:-1]
    train = np.where(obs[15:609, :, 8] > 0, obs[15:609, :, 0], np.nan).astype(float)
    inputs = load(model_dir / "features.npz")
    with threadpool_limits(1, user_api="blas"):
        ordinary = lm.unit(order(obs, train, model_dir, raw))
        bank = rebuild(data, 594, wide)
        state = lm.classify(obs, wide)[608:]
        p0 = lm.demean(
            np.where(
                state != 0, bank["old_event"].clip(-0.115, 0.115), 0.00058 * ordinary
            )
        )
        px = obs[:, :, [0, 2, 3, 4, 5, 6, 7, 8]].copy()
        fixed = np.stack(
            [
                sl.predict_day(
                    px[j + 594 : j + 609],
                    p0[j],
                    ordinary[j],
                    state[j] != 0,
                    inputs,
                    0.6,
                )
                for j in range(len(p0))
            ]
        )
        return fixed + correct_events(obs[594:], wide, bank)
