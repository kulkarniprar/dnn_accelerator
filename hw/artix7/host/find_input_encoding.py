"""Work out how a CIFAR-10 image becomes the FINN model's int8 input, and save it.

Training does ToTensor (x/255) -> Normalize(mean, std) -> input quantizer (scale s), so the
int8 input is q = round(a*x + b) per channel with a = 1/(255*std*s), b = -mean/(std*s).
This script recovers a, b by matching the build's golden_input.npy against the CIFAR images
it came from, checks the formula reproduces it exactly, and writes input_encoding.json into
every build dir given.

    python3 hw/artix7/host/find_input_encoding.py artifacts/hw_builds/artix7/a_base \\
        artifacts/hw_builds/artix7/a_ours artifacts/hw_builds/artix7/a_ours_680

Golden inputs from Stage 8 (artifacts/stage8/patched) are synthetic test vectors, not CIFAR
images, so they cannot be matched. The mapping depends only on the preprocessing and the input
quantizer, which every model of this pipeline shares (patch_for_finn.py T3, scale 0.016744),
so copy it from a build whose golden inputs are CIFAR images:

    python3 hw/artix7/host/find_input_encoding.py --from artifacts/hw_builds/artix7/a_base \\
        artifacts/hw_builds/artix7/a_ours artifacts/hw_builds/artix7/a_ours_680
"""
import argparse, json, os, pickle, sys
import numpy as np

CIFAR = os.path.join("data", "cifar10", "cifar-10-batches-py")


def load(name):
    with open(os.path.join(CIFAR, name), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)


def find_source(g, sets):
    """For each golden image, the CIFAR image with the highest per-channel correlation."""
    gz = g.reshape(len(g), 3, -1).astype(np.float64)
    gz = (gz - gz.mean(-1, keepdims=True)) / (gz.std(-1, keepdims=True) + 1e-9)
    found = []
    for name, x in sets:
        xz = x.reshape(len(x), 3, -1).astype(np.float32)
        xz = (xz - xz.mean(-1, keepdims=True)) / (xz.std(-1, keepdims=True) + 1e-9)
        corr = np.einsum("icp,ncp->in", gz.astype(np.float32), xz) / (3 * xz.shape[-1])
        for i in range(len(g)):
            j = int(np.argmax(corr[i]))
            found.append((float(corr[i, j]), i, name, j))
    best = {}
    for c, i, name, j in found:
        if i not in best or c > best[i][0]:
            best[i] = (c, name, j)
    return best


def main(builds):
    ref = builds[0]
    g = np.load(os.path.join(ref, "golden", "golden_input.npy")).astype(np.float64)
    g = g.reshape((-1,) + g.shape[-3:])
    if g.shape[-1] == 3:
        g = g.transpose(0, 3, 1, 2)
    print("golden_input:", g.shape, "range", g.min(), g.max())

    sets = [("test_batch", load("test_batch"))] + [("data_batch_%d" % k, load("data_batch_%d" % k)) for k in range(1, 6)]
    by = dict(sets)
    best = find_source(g, sets)
    for i in sorted(best):
        print("  golden[%d] <- %s[%d]  (corr %.4f)" % (i, best[i][1], best[i][2], best[i][0]))
    if min(c for c, _, _ in best.values()) < 0.99:
        sys.exit("the golden inputs are not CIFAR-10 images (correlation < 0.99), e.g. synthetic test "
                 "vectors. Copy the mapping from a build with CIFAR golden inputs instead:\n"
                 "  python3 hw/artix7/host/find_input_encoding.py --from artifacts/hw_builds/artix7/a_base "
                 + " ".join(builds))

    x = np.stack([by[n][j] for _, n, j in (best[i] for i in sorted(best))]).astype(np.float64)
    a, b = np.zeros(3), np.zeros(3)
    for c in range(3):                                # least squares per channel: g ~ a*x + b
        xc, gc = x[:, c].ravel(), g[:, c].ravel()
        keep = (gc > -128) & (gc < 127)               # leave out clipped values
        A = np.stack([xc[keep], np.ones(keep.sum())], 1)
        a0, b0 = np.linalg.lstsq(A, gc[keep], rcond=None)[0]
        best_fit = (-1, a0, b0)                       # refine so the rounding matches exactly
        for da in np.linspace(-2e-3, 2e-3, 81) * a0:
            for db in np.linspace(-0.6, 0.6, 61):
                hit = np.mean(np.clip(np.round(xc * (a0 + da) + b0 + db), -128, 127) == gc)
                if hit > best_fit[0]:
                    best_fit = (hit, a0 + da, b0 + db)
        a[c], b[c] = best_fit[1], best_fit[2]
    q = np.clip(np.round(x * a[None, :, None, None] + b[None, :, None, None]), -128, 127)
    exact = float(np.mean(q == g))
    print("per-channel a =", a, " b =", b)
    print("formula reproduces golden_input: %.2f%% of values exact, max diff %d" % (100 * exact, np.abs(q - g).max()))
    print("old encoding (x-128) would match: %.2f%%" % (100 * np.mean(np.clip(x - 128, -128, 127) == g)))
    if exact < 0.99:
        sys.exit("the per-channel fit reproduces only %.2f%% of the golden values (need 99%%): the input "
                 "pipeline is not a per-channel affine map; no input_encoding.json written" % (100 * exact))

    for bdir in builds:
        gi = os.path.join(bdir, "golden", "golden_input.npy")
        if bdir != ref and os.path.exists(gi):
            gb = np.load(gi).astype(np.float64).reshape(g.shape[:1] + (-1,))
            if not np.array_equal(gb, g.reshape(len(g), -1)):
                print("  %s has a different golden input; run this script on it separately" % bdir)
                continue
        with open(os.path.join(bdir, "input_encoding.json"), "w") as f:
            json.dump({"a": a.tolist(), "b": b.tolist(), "exact_fraction": exact,
                       "formula": "q = clip(round(a[c]*pixel + b[c]), -128, 127)"}, f, indent=1)
        print("wrote", os.path.join(bdir, "input_encoding.json"))


def copy_from(src, builds):
    p = os.path.join(src, "input_encoding.json")
    if not os.path.exists(p):
        sys.exit("%s has no input_encoding.json; run this script on it first" % src)
    enc = json.load(open(p))
    enc["copied_from"] = src
    for bdir in builds:
        with open(os.path.join(bdir, "input_encoding.json"), "w") as f:
            json.dump(enc, f, indent=1)
        print("wrote", os.path.join(bdir, "input_encoding.json"), "(from %s)" % src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("builds", nargs="+", help="build dirs (artifacts/hw_builds/artix7/<name>)")
    ap.add_argument("--from", dest="src", default=None,
                    help="copy input_encoding.json from this build instead of fitting it")
    args = ap.parse_args()
    if args.src:
        copy_from(args.src, args.builds)
    else:
        main(args.builds)
