"""Run as python -m stocklab.retrain using the fixed four-epoch specification."""

from pathlib import Path
import argparse
import torch
from paths_local import ROOT, HERE
from .panel import load_panel, FEATURE_NAMES
from .master import MASTER, standardize_daily, masked_mse
from .master_features import expand

SPLITS = ROOT.parent / "splits"


def prepare(cut=594, end=594):
    assert 0 < cut <= end <= 594
    p = load_panel(
        SPLITS,
        15,
        fit_days=cut + 15,
        include_test=False,
        include_bars=True,
    )
    p.split_indices = {"train": torch.arange(cut)}
    p.windows = p.windows[:end]
    p.raw_windows = p.raw_windows[:end]
    p.volume = p.volume[: end + 15]
    p.close = p.close[: end + 15]
    seq = p.windows
    names = expand(p)
    factors = p.windows[:, :, -1, len(FEATURE_NAMES) :].contiguous()
    p.windows = seq
    target, valid, scale = standardize_daily(p.target[:cut], p.traded[:cut])
    return (
        seq,
        factors,
        target.float(),
        p.traded[:cut],
        torch.arange(cut)[valid],
        scale,
        names,
        p,
    )


def train(prepared, seed=42):
    seq, factors, y, traded, ids, scale, names, p = prepared
    torch.manual_seed(seed)
    net = MASTER(128, 6, factors.size(-1))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
    for epoch in range(1, 5):
        net.train()
        for d in ids[torch.randperm(len(ids))].split(4):
            optimizer.zero_grad(set_to_none=True)
            out = net(seq[d], factors[d])
            loss = masked_mse(out, y[d], traded[d])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        print("training days", len(ids), "seed", seed, "epoch", epoch, flush=True)
    return net.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=HERE / "master.pt")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(args.threads)
    data = prepare()
    net = train(data)
    seq, factors, _, _, _, scale, names, p = data
    ck = dict(
        state=net.state_dict(),
        epoch=4,
        width=128,
        tickers=p.tickers,
        factor_count=factors.size(-1),
        feature_names=names,
        center=p.feature_center,
        scale=p.feature_scale,
        label="daily",
        target_scale=scale,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
