"""Live demo: pick an image on the laptop, classify it on the EDGE Artix-7, show the result.

The laptop window shows the photo, the 32x32 input the FPGA sees, the predicted class with
its top-5 scores, the on-chip latency, and the resources of the design on the board.
The board shows the class too: "C  n" on the 7-segment display and the class name on the LCD.

    # your own photos (any size, jpg/png)
    python3 hw/artix7/host/demo.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 cat.jpg dog.png

    # a folder of photos
    python3 hw/artix7/host/demo.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 ~/Pictures/test/

    # random CIFAR-10 test images (shows the true label too)
    python3 hw/artix7/host/demo.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 --cifar 10

In the window: Space / Right arrow = next image, Left arrow = previous, R = run the same
image again, Q = quit. Program the matching bitstream first (program_fpga.tcl).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from artix_host import ArtixFinn, load_cifar10_test  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DEVICE = {"LUT": 32600, "FF": 65200, "BRAM_tiles": 75, "DSP": 120}   # XC7A50T
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# ------------------------------------------------------------------ inputs
def load_photo(path):
    """Any photo -> (original RGB array, 32x32x3 uint8 centre crop the FPGA sees)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    crop = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    small = crop.resize((32, 32), Image.BICUBIC if not hasattr(Image, "Resampling")
                        else Image.Resampling.BICUBIC)
    return np.asarray(im), np.asarray(small, dtype=np.uint8)


def collect_items(args):
    items = []                                  # (title, original, 32x32, true label or None)
    for p in args.images:
        p = os.path.expanduser(p)
        files = sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(IMG_EXT)) \
            if os.path.isdir(p) else [p]
        for f in files:
            orig, small = load_photo(f)
            items.append((os.path.basename(f), orig, small, None))
    if args.cifar:
        x, y = load_cifar10_test(args.repo)
        rng = np.random.default_rng(args.seed)
        for i in rng.choice(len(x), size=args.cifar, replace=False):
            items.append(("CIFAR-10 test #%d" % i, x[i], x[i], int(y[i])))
    if not items:
        sys.exit("no images: give image files/folders or --cifar N")
    return items


# ------------------------------------------------------------------ design info
def design_info(build):
    info = {"name": os.path.basename(build.rstrip("/"))}
    for fn, key in (("artix_io.json", "io"), (os.path.join("vivado", "summary.json"), "summary")):
        path = os.path.join(build, fn)
        if os.path.exists(path):
            with open(path) as f:
                info[key] = json.load(f)
    return info


def check_bitstream(acc, info):
    """Measure cycles/image on the board and compare with this build's FINN estimate."""
    expect = info.get("io", {}).get("finn_estimate", {}).get("max_cycles")
    c1, _, _ = acc.bench(10)
    c2, _, _ = acc.bench(50)
    ii = (c2 - c1) / 40.0
    fps = acc.clk_hz / ii
    ok = expect is None or abs(ii - expect) / expect < 0.03
    if not ok:
        print("WARNING: the board runs %.0f cycles/image but %s expects %d. "
              "Is the right bitstream programmed?" % (ii, info["name"], expect))
    return ii, fps, ok


def softmax(v):
    v = np.asarray(v, dtype=np.float64)
    e = np.exp(v - v.max())
    return e / e.sum()


# ------------------------------------------------------------------ window
class Demo:
    def __init__(self, acc, items, info, ii, fps, ok):
        import matplotlib.pyplot as plt
        self.plt, self.acc, self.items, self.info = plt, acc, items, info
        self.ii, self.fps, self.ok = ii, fps, ok
        self.k = 0
        self.fig = plt.figure(figsize=(13, 6.2))
        try:
            self.fig.canvas.manager.set_window_title("FINN on EDGE Artix-7 - %s" % info["name"])
        except Exception:
            pass
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def run_one(self):
        title, orig, small, label = self.items[self.k]
        t0 = time.perf_counter()
        cls, cyc, vals = self.acc.classify(small)
        rtt = (time.perf_counter() - t0) * 1e3
        return title, orig, small, label, cls, cyc, np.asarray(vals, dtype=np.float64), rtt

    def draw(self):
        title, orig, small, label, cls, cyc, vals, rtt = self.run_one()
        p = softmax(vals)
        lat_us = cyc / self.acc.clk_hz * 1e6
        print("[%d/%d] %-28s -> %-10s (%.1f%%)  on-chip %.1f us  round trip %.1f ms%s" % (
            self.k + 1, len(self.items), title, CLASSES[cls], 100 * p[cls], lat_us, rtt,
            "" if label is None else "  true: %s" % CLASSES[label]))

        fig = self.fig
        fig.clf()
        gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.25], height_ratios=[1, 1],
                              wspace=0.28, hspace=0.35, left=0.04, right=0.98, top=0.86, bottom=0.1)

        a0 = fig.add_subplot(gs[:, 0])
        a0.imshow(orig)
        a0.set_title("Image on the laptop\n%s" % title, fontsize=10)
        a0.axis("off")

        a1 = fig.add_subplot(gs[0, 1])
        a1.imshow(small, interpolation="nearest")
        a1.set_title("What the FPGA sees (32x32)", fontsize=10)
        a1.axis("off")

        a2 = fig.add_subplot(gs[1, 1])
        top = np.argsort(p)[::-1][:5]
        colors = ["#2a7de1" if i == cls else "#b8bcc4" for i in top]
        a2.barh(range(5)[::-1], p[top] * 100, color=colors)
        a2.set_yticks(range(5)[::-1])
        a2.set_yticklabels([CLASSES[i] for i in top], fontsize=9)
        a2.set_xlim(0, 100)
        a2.set_xlabel("confidence (%)", fontsize=9)
        a2.set_title("Top-5 scores", fontsize=10)
        for s in ("top", "right"):
            a2.spines[s].set_visible(False)

        a3 = fig.add_subplot(gs[:, 2])
        a3.axis("off")
        verdict = ""
        if label is not None:
            verdict = "   correct" if label == cls else "   wrong (true: %s)" % CLASSES[label]
        lines = [
            ("Prediction", None),
            ("%s  (%.1f%%)%s" % (CLASSES[cls], 100 * p[cls], verdict), "big"),
            ("board shows: 7-seg \"C  %d\", LCD \"Class:%s\"" % (cls, CLASSES[cls]), "small"),
            ("", None),
            ("Latency", None),
            ("on-chip      %.2f ms  (%s cycles)" % (lat_us / 1e3, "{:,}".format(cyc)), None),
            ("round trip   %.1f ms  (incl. USB-UART)" % rtt, None),
            ("throughput   %.0f images/s" % self.fps, None),
            ("", None),
            ("Design on the board: %s" % self.info["name"], None),
        ]
        s = self.info.get("summary", {})
        tot = s.get("total", {})
        for key, name in (("LUT", "LUTs"), ("FF", "Flip-flops"), ("BRAM_tiles", "BRAM tiles"), ("DSP", "DSPs")):
            if key in tot:
                lines.append(("%-11s %6s / %-6s (%4.1f%%)" % (name, "{:,}".format(int(round(tot[key]))),
                              "{:,}".format(DEVICE[key]), 100.0 * tot[key] / DEVICE[key]), None))
        if "power_w_vivado_estimate" in s:
            lines.append(("Power (Vivado est.)  %.3f W" % s["power_w_vivado_estimate"]["total"], None))
        if "wns_ns" in s:
            lines.append(("Timing slack @ %d MHz  %+.3f ns" % (s.get("clk_mhz", 100), s["wns_ns"]), None))
        if not self.ok:
            lines.append(("WARNING: wrong bitstream on the board?", "warn"))

        y = 0.98
        for text, style in lines:
            if style is None and text in ("Prediction", "Latency") or text.startswith("Design on"):
                a3.text(0, y, text, fontsize=11, fontweight="bold", va="top", transform=a3.transAxes)
            elif style == "big":
                a3.text(0, y, text, fontsize=16, fontweight="bold", color="#2a7de1", va="top",
                        transform=a3.transAxes)
                y -= 0.03
            elif style == "small":
                a3.text(0, y, text, fontsize=8.5, color="#666666", va="top", transform=a3.transAxes)
            elif style == "warn":
                a3.text(0, y, text, fontsize=9, color="#c0392b", va="top", transform=a3.transAxes)
            else:
                a3.text(0, y, text, fontsize=9.5, family="monospace", va="top", transform=a3.transAxes)
            y -= 0.055

        fig.suptitle("FINN CNN on EDGE Artix-7 (XC7A50T)  -  image %d of %d   "
                     "[Space/Right: next   Left: previous   R: rerun   Q: quit]"
                     % (self.k + 1, len(self.items)), fontsize=11)
        fig.canvas.draw_idle()

    def on_key(self, ev):
        if ev.key in (" ", "right", "n"):
            self.k = (self.k + 1) % len(self.items)
        elif ev.key in ("left", "p"):
            self.k = (self.k - 1) % len(self.items)
        elif ev.key == "r":
            pass
        elif ev.key in ("q", "escape"):
            self.plt.close(self.fig)
            return
        else:
            return
        self.draw()

    def show(self, save=None):
        self.draw()
        if save:
            self.fig.savefig(save, dpi=110)
            print("saved", save)
        else:
            self.plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="image files or folders")
    ap.add_argument("--build", required=True, help="build dir of the bitstream on the board")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--cifar", type=int, default=0, help="add N random CIFAR-10 test images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default=".", help="repo root (for data/cifar10)")
    ap.add_argument("--save", default=None, help="save the first result as a PNG instead of opening a window")
    a = ap.parse_args()

    items = collect_items(a)
    info = design_info(a.build)
    acc = ArtixFinn(a.build, a.port)
    if acc.encoding != "affine":
        print("note: no input_encoding.json in %s - run find_input_encoding.py first for correct accuracy" % a.build)
    ii, fps, ok = check_bitstream(acc, info)
    print("board: %s, %.0f cycles/image = %.0f images/s" % (info["name"], ii, fps))
    Demo(acc, items, info, ii, fps, ok).show(a.save)
    acc.close()


if __name__ == "__main__":
    main()
