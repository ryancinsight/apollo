"""Compare two release alloc_audit binaries on this runner, one fresh process per case.

Build the same bench sources against both revisions. Example:
taskset -c 2 python3 scripts/compare_nd.py /tmp/base /tmp/candidate
Warm timings are medians of eleven calls. Warm counts sum those calls.
The Leto pair matches axis 0 geometry, but is an isolated control, not a
subtraction estimate. The 1-D denominator is one serial traversal of the volume.
"""
import os
import statistics
import subprocess
import sys

CASES = [f"{p}-{n}" for p in ("f32", "f64") for n in (64, 256, 1024)]


def sample(binary, case):
    output = subprocess.check_output(
        [binary], text=True, env=dict(os.environ, APOLLO_ND=case)
    )
    rows = {}
    for line in output.splitlines():
        name, ns, calls, size = line.split(",")
        rows[name] = (int(ns), int(calls), int(size))
    return rows


def compare(base, candidate):
    failed = []
    print("case,phase,before_ns,after_ns,before_calls,after_calls,before_bytes,after_bytes,after_ns_per_point,after_vs_lines")
    for case in CASES:
        a, b = [], []
        for reverse in (False, True, True, False, False, True):
            arms = [(base, a), (candidate, b)]
            for path, results in (reversed(arms) if reverse else arms):
                results.append(sample(path, case))
        n = int(case.split("-")[1])
        rank = 3 if n == 64 else 2
        for phase in a[0]:
            old, new = [
                [statistics.median(v) for v in zip(*(r[phase] for r in runs))]
                for runs in (a, b)
            ]
            ratio = statistics.median(r[phase][0] / r["lines"][0] for r in b)
            print(case, phase, *[v for pair in zip(old, new) for v in pair],
                  round(new[0] / n**rank, 3), round(ratio, 3), sep=",", flush=True)
            if phase.startswith("axis") or phase == "full":
                # Reject a repeated slowdown, not an isolated scheduler outlier.
                losses = sum(y[phase][0] > 1.20 * x[phase][0] for x, y in zip(a, b))
                if losses >= 5 or ratio > (rank if phase == "full" else 1) * 30:
                    failed.append((case, phase, "timing"))
            if phase == "full" and (new[1] > old[1] or new[2] > old[2]):
                failed.append((case, phase, "allocation"))
    if failed:
        raise SystemExit(f"ND budget exceeded: {failed}")


if __name__ == "__main__":
    compare(*sys.argv[1:])
