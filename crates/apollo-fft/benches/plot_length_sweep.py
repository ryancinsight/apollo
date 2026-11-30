#!/usr/bin/env python3
"""Plot and analyse a length-sweep benchmark CSV.

Reads the CSV produced by `benches/length_sweep.rs`
(`scalar,n,plan_ns,fwd_ns,inv_ns`), optionally joins a routes file
(`n,route` CSV, produced from the awkward-length sweep test's routing
table), and writes an SVG with two panels:

- log-log: every swept length, runtime vs the n*log2(n) reference trend;
- linear: the dense band (n <= 512) where routing cliffs live.

It also prints the trend analysis: the fitted cost per n*log2(n) unit
(median over power-of-two and smooth lengths) and the standout-poor
lengths — those whose forward runtime exceeds STANDOUT_RATIO times the
trend prediction — with their kernel route where known.

Usage:
    python3 plot_length_sweep.py length_sweep.csv \
        [--routes routes.csv] [--after length_sweep_after.csv] \
        [--out length_sweep.svg]
"""

import argparse
import csv
import math
import sys

STANDOUT_RATIO = 2.5


def load_csv(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(
                (
                    row["scalar"],
                    int(row["n"]),
                    int(row["plan_ns"]),
                    int(row["fwd_ns"]),
                    int(row["inv_ns"]),
                )
            )
    return rows


def load_routes(path):
    routes = {}
    if not path:
        return routes
    with open(path) as f:
        for row in csv.DictReader(f):
            routes[int(row["n"])] = row["route"]
    return routes


def is_smooth(n):
    for p in (2, 3, 5, 7, 11, 13, 17, 23):
        while n % p == 0:
            n //= p
    return n == 1


def trend_fit(rows, scalar):
    """Median cost per n*log2(n) over power-of-two and smooth lengths."""
    ratios = []
    for (s, n, _plan, fwd, _inv) in rows:
        if s != scalar or n < 8:
            continue
        if n & (n - 1) == 0 or is_smooth(n):
            ratios.append(fwd / (n * math.log2(n)))
    ratios.sort()
    return ratios[len(ratios) // 2] if ratios else 0.0


def standouts(rows, scalar, routes):
    k = trend_fit(rows, scalar)
    out = []
    for (s, n, _plan, fwd, _inv) in rows:
        if s != scalar or n < 8:
            continue
        pred = k * n * math.log2(n)
        if pred > 0 and fwd / pred >= STANDOUT_RATIO:
            out.append((fwd / pred, n, fwd, routes.get(n, "?")))
    out.sort(reverse=True)
    return k, out


# --- minimal SVG rendering -------------------------------------------------

def scale(v, lo, hi, a, b):
    if hi == lo:
        return (a + b) / 2
    return a + (v - lo) * (b - a) / (hi - lo)


def panel(svg, x0, y0, w, h, title, series, trend_k, logx, logy, xmax=None):
    """series: list of (label, [(n, ns)], colour)."""
    pts = [p for _l, data, _c in series for p in data]
    if xmax:
        pts = [p for p in pts if p[0] <= xmax]
    xs = [math.log10(n) if logx else n for n, _ in pts]
    ys = [math.log10(t) if logy else t for _n, t in pts]
    xlo, xhi = min(xs), max(xs)
    ylo, yhi = min(ys), max(ys)
    pad = 0.05 * (yhi - ylo or 1)
    ylo, yhi = ylo - pad, yhi + pad
    svg.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#888"/>')
    svg.append(f'<text x="{x0 + 6}" y="{y0 + 16}" font-size="12" fill="#ddd">{title}</text>')
    # trend line: t = k * n log2 n
    tx = []
    n_min = min(n for n, _ in pts)
    n_max = max(n for n, _ in pts)
    steps = 60
    for i in range(steps + 1):
        n = n_min * (n_max / n_min) ** (i / steps) if logx else n_min + (n_max - n_min) * i / steps
        if n < 2:
            continue
        t = trend_k * n * math.log2(n)
        tx.append(
            (
                scale(math.log10(n) if logx else n, xlo, xhi, x0, x0 + w),
                scale(math.log10(t) if logy else t, ylo, yhi, y0 + h, y0),
            )
        )
    d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(tx))
    svg.append(f'<path d="{d}" fill="none" stroke="#e6a817" stroke-width="1.2"/>')
    for _label, data, colour in series:
        for n, t in data:
            if xmax and n > xmax:
                continue
            cx = scale(math.log10(n) if logx else n, xlo, xhi, x0, x0 + w)
            cy = scale(math.log10(t) if logy else t, ylo, yhi, y0 + h, y0)
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2" fill="{colour}"/>')
    # axis captions
    svg.append(
        f'<text x="{x0 + 6}" y="{y0 + h - 6}" font-size="10" fill="#aaa">n range {n_min}..{n_max}</text>'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--routes")
    ap.add_argument("--after")
    ap.add_argument("--out", default="length_sweep.svg")
    args = ap.parse_args()

    rows = load_csv(args.csv)
    routes = load_routes(args.routes)
    after = load_csv(args.after) if args.after else None

    for scalar in ("f64", "f32"):
        k, bad = standouts(rows, scalar, routes)
        if k == 0:
            continue
        print(f"[{scalar}] trend cost per n*log2(n): {k:.2f} ns; standouts (>={STANDOUT_RATIO}x trend): {len(bad)}")
        for ratio, n, fwd, route in bad[:25]:
            print(f"  n={n:6} fwd={fwd:>10} ns  {ratio:5.2f}x trend  route={route}")
        if after:
            _k2, bad2 = standouts(after, scalar, routes)
            print(f"[{scalar}] after: standouts: {len(bad2)}")
            for ratio, n, fwd, route in bad2[:25]:
                print(f"  n={n:6} fwd={fwd:>10} ns  {ratio:5.2f}x trend  route={route}")

    f64 = [(n, fwd) for (s, n, _p, fwd, _i) in rows if s == "f64"]
    series = [("before", f64, "#4da3ff")]
    if after:
        f64a = [(n, fwd) for (s, n, _p, fwd, _i) in after if s == "f64"]
        series.append(("after", f64a, "#7be382"))
    k = trend_fit(rows, "f64")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="430" style="background:#111">']
    panel(svg, 20, 20, 560, 390, "f64 forward, log-log (gold: n*log2(n) trend)", series, k, True, True)
    panel(svg, 600, 20, 560, 390, "f64 forward, dense band n<=512, linear", series, k, False, False, xmax=512)
    svg.append("</svg>")
    with open(args.out, "w") as f:
        f.write("\n".join(svg))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
