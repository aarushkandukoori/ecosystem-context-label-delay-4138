"""Figure for a toy illustration on synthetic data.

Uses matplotlib (Agg backend) when it is installed and working. Otherwise it
falls back to a tiny built-in PNG writer (standard library only), so the demo
still runs end to end and still writes results/figure.png.
"""
import struct
import zlib

MPL_CURVES = [dict(color="black", linestyle="-", marker="o"),
              dict(color="0.35", linestyle="--", marker="s"),
              dict(color="0.55", linestyle="-.", marker="^")]
MPL_REFS = [dict(color="black", linestyle=":", linewidth=1.3),
            dict(color="0.5", linestyle=(0, (6, 3)), linewidth=1.2)]
PX_CURVES = [(0, None, "filled"), (90, (10, 5), "hollow"), (150, (3, 4), "cross")]
PX_REFS = [(0, (2, 4)), (120, (12, 6))]


def make_figure(path, windows, curves, refs, title, ylabels):
    """curves: name -> list of (auc, recall) per window. refs: name -> (auc,
    recall). Returns a short string naming the renderer used."""
    try:
        _plot_matplotlib(path, windows, curves, refs, title, ylabels)
        return "matplotlib"
    except Exception as exc:  # matplotlib missing or broken
        _plot_builtin(path, windows, curves, refs, title, ylabels)
        return "built-in PNG writer (matplotlib unavailable: %s)" % type(exc).__name__


def _plot_matplotlib(path, windows, curves, refs, title, ylabels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = list(range(len(windows)))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    for p, (ax, ylabel) in enumerate(zip(axes, ylabels)):
        for (name, vals), st in zip(curves.items(), MPL_CURVES):
            ax.plot(xs, [v[p] for v in vals], label=name, linewidth=1.6,
                    markersize=5, **st)
        for (name, val), st in zip(refs.items(), MPL_REFS):
            ax.axhline(val[p], label=name, **st)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(w) for w in windows])
        ax.set_xlabel("Summary window (days)")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="0.9", linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.5,
               frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.3, wspace=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 3x5 bitmap font for the fallback renderer (rows top to bottom).
FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111",
    "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111",
    "7": "111001010010010", "8": "111101111101111", "9": "111101111001110",
    ".": "000000000000010", ",": "000000000010100", "-": "000000111000000",
    "(": "001010010010001", ")": "100010010010100", "%": "101001010100101",
    "=": "000111000111000", "/": "001001010100100", ":": "000010000010000",
    "+": "000010111010000", " ": "000000000000000",
}


def text_width(s, scale=2):
    return 4 * scale * len(s) - scale


class Canvas:
    """Minimal grayscale raster with lines, boxes, markers and text."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, g):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = g

    def rect(self, x0, y0, x1, y1, g, fill=True):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if fill or x in (x0, x1) or y in (y0, y1):
                    self.dot(x, y, g)

    def line(self, x0, y0, x1, y1, g, dash=None, width=2):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            if dash and (i % (dash[0] + dash[1])) >= dash[0]:
                continue
            x = int(round(x0 + (x1 - x0) * i / n))
            y = int(round(y0 + (y1 - y0) * i / n))
            for dx in range(width):
                for dy in range(width):
                    self.dot(x + dx, y + dy, g)

    def marker(self, x, y, g, kind):
        if kind == "filled":
            self.rect(x - 4, y - 4, x + 4, y + 4, g, True)
        elif kind == "hollow":
            self.rect(x - 4, y - 4, x + 4, y + 4, 255, True)
            self.rect(x - 4, y - 4, x + 4, y + 4, g, False)
            self.rect(x - 3, y - 3, x + 3, y + 3, g, False)
        else:
            self.line(x - 4, y - 4, x + 4, y + 4, g, None, 2)
            self.line(x - 4, y + 4, x + 4, y - 4, g, None, 2)

    def text(self, x, y, s, scale=2, g=0):
        for ch in s.upper():
            glyph = FONT.get(ch, FONT[" "])
            for r in range(5):
                for c in range(3):
                    if glyph[r * 3 + c] == "1":
                        self.rect(x + c * scale, y + r * scale,
                                  x + c * scale + scale - 1,
                                  y + r * scale + scale - 1, g, True)
            x += 4 * scale

    def save(self, path):
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


def _plot_builtin(path, windows, curves, refs, title, ylabels):
    cv = Canvas(900, 540)
    cv.text((900 - text_width(title)) // 2, 12, title)
    names, rnames = list(curves), list(refs)
    for p, ylabel in enumerate(ylabels):
        left, right, top, bottom = p * 450 + 70, p * 450 + 430, 70, 390
        vals = [v[p] for n in names for v in curves[n]] + [refs[n][p] for n in rnames]
        lo, hi = min(vals), max(vals)
        pad = 0.1 * (hi - lo) or 0.01
        lo, hi = lo - pad, hi + pad

        def ypix(v):
            return int(round(bottom - (v - lo) / (hi - lo) * (bottom - top)))

        def xpix(i):
            return int(round(left + (i + 0.5) / len(windows) * (right - left)))
        cv.text(left + (right - left - text_width(ylabel)) // 2, 46, ylabel)
        cv.rect(left, top, right, bottom, 0, fill=False)
        for k in range(5):
            v = lo + (hi - lo) * k / 4.0
            lab = "%.2f" % v
            cv.line(left - 4, ypix(v), left, ypix(v), 0, None, 1)
            cv.text(left - 8 - text_width(lab), ypix(v) - 5, lab)
        for i, w in enumerate(windows):
            cv.line(xpix(i), bottom, xpix(i), bottom + 4, 0, None, 1)
            cv.text(xpix(i) - text_width(str(w)) // 2, bottom + 8, str(w))
        xl = "Summary window (days)"
        cv.text(left + (right - left - text_width(xl)) // 2, bottom + 26, xl)
        for name, (g, dash) in zip(rnames, PX_REFS):
            cv.line(left + 1, ypix(refs[name][p]), right - 1, ypix(refs[name][p]), g, dash, 1)
        for name, (g, dash, mk) in zip(names, PX_CURVES):
            pts = [(xpix(i), ypix(v[p])) for i, v in enumerate(curves[name])]
            for a, b in zip(pts, pts[1:]):
                cv.line(a[0], a[1], b[0], b[1], g, dash, 2)
            for x, y in pts:
                cv.marker(x, y, g, mk)
    legend = [(n, g, d, m, 2) for n, (g, d, m) in zip(names, PX_CURVES)]
    legend += [(n, g, d, None, 1) for n, (g, d) in zip(rnames, PX_REFS)]
    for i, (name, g, dash, mk, width) in enumerate(legend):
        x0, y0 = 40 + (i % 2) * 440, 452 + (i // 2) * 26
        cv.line(x0, y0 + 5, x0 + 36, y0 + 5, g, dash, width)
        if mk:
            cv.marker(x0 + 18, y0 + 5, g, mk)
        cv.text(x0 + 46, y0, name)
    cv.save(path)
