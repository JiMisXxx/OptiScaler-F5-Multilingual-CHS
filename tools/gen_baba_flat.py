#!/usr/bin/env python3
"""Writes RunNetFlatA / RunNetFlatB for baba_neural_sharpen.hlsl from the weights in that file.

The Neural (BaBa) shader subtracts the network's answer for a flat patch (all 9 taps equal to the local mean).
With one input and PReLU activations that answer is piecewise linear in the mean, so instead of running the network
a second time the shader evaluates a base line plus one hinge per breakpoint. The breakpoints are exact (found
analytically, not sampled), so the result matches the network for any mean, float32 rounding aside.

  python tools/gen_baba_flat.py              print the HLSL block
  python tools/gen_baba_flat.py --check      compare the block in the shader with a fresh one (exit 1 on a miss)
  python tools/gen_baba_flat.py --write      replace the block in the shader
"""
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

SHADER = Path(__file__).resolve().parent.parent / "OptiScaler/shaders/rcas/precompile/baba_neural_sharpen.hlsl"
BEGIN = "// BEGIN GENERATED FLAT PATCH (tools/gen_baba_flat.py)"
END = "// END GENERATED FLAT PATCH"


def parse(src):
    out = {}
    for m in re.finditer(r"static const float(?:4)?\s+([AB]_\w+)(?:\[\d+\])?\s*=\s*([^;]*);", src):
        out[m.group(1)] = [float(x) for x in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", m.group(2))]
    return out


def flat_net(w, p):
    """Returns f(m) as exact pieces: (base slope/intercept at the first piece, [(breakpoint, slope change)])."""
    lw, lb, la = w[p + "Local_W"], w[p + "Local_B"], w[p + "Local_A"]
    mw, mb, ma = w[p + "Mix_W"], w[p + "Mix_B"], w[p + "Mix_A"]
    ow, ob = w[p + "Out_W"], w[p + "Out_Bias"][0]

    # layer 1 channel c = group*4 + k:  z_c(m) = lb[c] + m * sum over the 9 taps of lw[(t*3+g)*4+k]
    sw = [sum(lw[(t * 3 + c // 4) * 4 + c % 4] for t in range(9)) for c in range(12)]
    # layer 2 output channel g*4 + comp: sum_i,k L1[i*4+k] * mw[(g*12 + i*4 + comp)*4 + k]
    mix = [[mw[((c // 4) * 12 + (j // 4) * 4 + c % 4) * 4 + j % 4] for j in range(12)] for c in range(12)]

    def net(m):
        z = [lb[c] + m * sw[c] for c in range(12)]
        a1 = [max(0.0, v) + min(0.0, v) * la[c] for c, v in enumerate(z)]
        u = [mb[c] + sum(mix[c][j] * a1[j] for j in range(12)) for c in range(12)]
        a2 = [max(0.0, v) + min(0.0, v) * ma[c] for c, v in enumerate(u)]
        return ob + sum(a2[c] * ow[c] for c in range(12))

    # layer 1 breakpoints, then layer 2 breakpoints inside every layer 1 interval
    b1 = sorted(-lb[c] / sw[c] for c in range(12) if sw[c] != 0.0)
    edges = [b1[0] - 1.0] + b1 + [b1[-1] + 1.0]
    bps = list(b1)

    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mid = 0.5 * (lo + hi)
        # the two outer intervals are open ended: a root far outside the first and last layer 1 breakpoint counts too
        lo_b = -math.inf if k == 0 else lo
        hi_b = math.inf if k == len(edges) - 2 else hi
        # inside the interval every layer 1 unit is a line: slope s1, value v1(m) = v1(mid) + s1 (m - mid)
        s1, v1 = [], []
        for c in range(12):
            z = lb[c] + mid * sw[c]
            s1.append(sw[c] * (1.0 if z > 0 else la[c]))
            v1.append(max(0.0, z) + min(0.0, z) * la[c])
        for c in range(12):
            slope = sum(mix[c][j] * s1[j] for j in range(12))
            val = mb[c] + sum(mix[c][j] * v1[j] for j in range(12))
            if slope != 0.0:
                root = mid - val / slope
                if lo_b < root < hi_b:
                    bps.append(root)

    bps = sorted(set(bps))
    pts = [bps[0] - 1.0] + bps + [bps[-1] + 1.0]
    # slope of every piece from its midpoint (secant of a line is exact up to rounding)
    slopes = []
    for lo, hi in zip(pts[:-1], pts[1:]):
        d = 1e-3 * (hi - lo)
        mid = 0.5 * (lo + hi)
        slopes.append((net(mid + d) - net(mid - d)) / (2 * d))
    changes = [(bps[i], slopes[i + 1] - slopes[i]) for i in range(len(bps))]
    f0 = net(pts[0])
    return pts[0], f0, slopes[0], changes, net


def block(w):
    lines = [BEGIN,
             "// Network answer for a flat patch (all 9 taps = mean). With one input and PReLU activations it is piecewise",
             "// linear in mean: a base line plus a hinge at every breakpoint, the same function as RunNetA/B on a flat patch",
             "// (float32 differs ~1e-6). Exact for any mean: the outer intervals are open ended.",
             "// Regenerate with tools/gen_baba_flat.py if the weights change."]
    for p, name in (("A_", "A"), ("B_", "B")):
        x0, f0, s0, ch, _ = flat_net(w, p)
        lines.append("float RunNetFlat%s(float mean)" % name)
        lines.append("{")
        lines.append("    float r = %.9g + %.9g * (mean - %.9g);" % (f0, s0, x0))
        for t, d in ch:
            lines.append("    r += %.9g * max(mean - %.9g, 0.0);" % (d, t))
        lines.append("    return r;")
        lines.append("}")
        lines.append("")
    lines[-1] = END
    return "\n".join(lines)


def main():
    src = SHADER.read_bytes().decode().replace("\r\n", "\n")
    w = parse(src)
    new = block(w)
    # self check against the full network on a grid
    for p in ("A_", "B_"):
        x0, f0, s0, ch, net = flat_net(w, p)
        worst = 0.0
        for i in range(-4000, 8001):
            m = i / 400.0
            f = f0 + s0 * (m - x0) + sum(d * max(m - t, 0.0) for t, d in ch)
            worst = max(worst, abs(f - net(m)))
        print("%s: %d breakpoints, max error %.2e over -10..20" % (p, len(ch), worst), file=sys.stderr)
        assert worst < 1e-5

    if "--write" in sys.argv or "--check" in sys.argv:
        m = re.search(re.escape(BEGIN) + r".*?" + re.escape(END), src, re.S)
        if "--check" in sys.argv:
            ok = bool(m) and m.group(0) == new
            print("flat patch block " + ("is current" if ok else "is STALE"), file=sys.stderr)
            sys.exit(0 if ok else 1)
        if not m:
            sys.exit("markers not found in the shader")
        out = src[:m.start()] + new + src[m.end():]
        SHADER.write_bytes(out.replace("\n", "\r\n").encode())
    else:
        print(new)


if __name__ == "__main__":
    main()
