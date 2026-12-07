"""
PC-side driver for the FINN accelerator on the EDGE Artix-7 board (UART protocol
implemented in hw/artix7/rtl/finn_host_if.v).

    pip install pyserial numpy matplotlib

    from artix_host import ArtixFinn
    acc = ArtixFinn("artifacts/hw_builds/artix7/a_base_1300", port="COM5")  # or /dev/ttyUSB1
    pred, latency_cycles = acc.classify(image_uint8_hwc)

CLI quick test:
    python hw/artix7/host/artix_host.py --build artifacts/hw_builds/artix7/a_base_1300 --port auto
"""
import argparse
import glob
import json
import os
import pickle
import struct
import sys
import time

import numpy as np

DEFAULT_BAUD = 2_000_000
CIFAR_DIR = os.path.join("data", "cifar10", "cifar-10-batches-py")
CIFAR_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class ProtocolError(RuntimeError):
    pass


def list_serial_ports():
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:
        return sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))


class ArtixFinn(object):
    def __init__(self, build_dir, port="auto", baud=DEFAULT_BAUD, timeout=5.0, serial_obj=None):
        self.build_dir = build_dir
        with open(os.path.join(build_dir, "artix_io.json")) as f:
            self.io = json.load(f)
        io = self.io
        if io["idt_bits"] != 8:
            raise ValueError("expected an 8-bit input datatype, got %s" % io["idt"])
        self.in_bytes = io["in_width"] // 8 * io["in_words_per_image"]
        self.out_bytes = io["out_width"] * io["out_words_per_image"] // 8
        self.clk_hz = io["clk_mhz"] * 1e6
        self.encoding = "raw_uint8" if io["idt"] == "UINT8" else "int8_shift" if io["idt"] == "INT8" else None
        # input_encoding.json (written by find_input_encoding.py): the training preprocessing
        # ToTensor -> Normalize(mean, std) -> input quantizer (scale), as an int8 affine map.
        self.affine = None
        enc_path = os.path.join(build_dir, "input_encoding.json")
        if os.path.exists(enc_path):
            with open(enc_path) as f:
                enc = json.load(f)
            self.affine = (np.asarray(enc["a"], dtype=np.float64), np.asarray(enc["b"], dtype=np.float64))
            self.encoding = "affine"
        self.timeout = timeout
        if serial_obj is not None:
            self.ser = serial_obj
        else:
            self.ser = self._open(port, baud)
        self.info = self.ping()

    # ------------------------------------------------------------------ io
    def _open(self, port, baud):
        import serial
        ports = list_serial_ports() if port == "auto" else [port]
        last = None
        for p in reversed(ports):          # FT2232H: UART is usually the higher-numbered port
            try:
                s = serial.Serial(p, baud, timeout=self.timeout)
                s.reset_input_buffer()
                self.ser = s
                self.ping()
                print("connected on %s @ %d baud" % (p, baud))
                return s
            except Exception as e:
                last = e
                try:
                    s.close()
                except Exception:
                    pass
        raise ProtocolError("no board answered on %s (%s). Is the bitstream loaded? Right port/baud?"
                            % (ports, last))

    def _read(self, n):
        buf = b""
        t_end = time.time() + self.timeout
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf += chunk
            elif time.time() > t_end:
                raise ProtocolError("timeout: got %d of %d bytes" % (len(buf), n))
        return buf

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    # ------------------------------------------------------------ commands
    def ping(self):
        self.ser.reset_input_buffer()
        self.ser.write(b"P")
        r = self._read(11)
        if r[0:1] != b"K":
            raise ProtocolError("bad ping reply %r" % r)
        in_w, in_words, out_w, out_words = struct.unpack("<HHHH", r[1:9])
        info = {"in_width": in_w, "in_words": in_words, "out_width": out_w, "out_words": out_words,
                "clk_mhz": r[9], "version": r[10]}
        exp = (self.io["in_width"], self.io["in_words_per_image"], self.io["out_width"],
               self.io["out_words_per_image"])
        if (in_w, in_words, out_w, out_words) != exp:
            raise ProtocolError("bitstream does not match %s: board says %s, json says %s"
                                % (self.build_dir, info, exp))
        return info

    def run_bytes(self, payload):
        """Send one encoded image, return (raw output bytes, latency cycles)."""
        if len(payload) != self.in_bytes:
            raise ValueError("payload %d bytes, expected %d" % (len(payload), self.in_bytes))
        self.ser.write(b"I" + bytes(payload))
        r = self._read(1 + self.out_bytes + 6)
        if r[0:1] != b"R":
            raise ProtocolError("bad run reply %r" % r[:8])
        cyc = int.from_bytes(r[1 + self.out_bytes:], "little")
        return r[1:1 + self.out_bytes], cyc

    def bench(self, n):
        """Replay the last image n times back-to-back. Returns (cycles, mismatch, raw output)."""
        if not 1 <= n <= 65535:
            raise ValueError("n must be 1..65535")
        self.ser.write(b"B" + struct.pack("<H", n))
        old = self.timeout
        self.timeout = max(old, 5.0 + n / 200.0)
        try:
            r = self._read(8 + self.out_bytes)
        finally:
            self.timeout = old
        if r[0:1] != b"T":
            raise ProtocolError("bad bench reply %r" % r[:8])
        return int.from_bytes(r[1:7], "little"), bool(r[7]), r[8:]

    # ------------------------------------------------------- encode/decode
    def encode_image(self, img_hwc_uint8):
        x = np.asarray(img_hwc_uint8)
        if x.shape != (32, 32, 3):
            raise ValueError("expected 32x32x3 uint8 image, got %s" % (x.shape,))
        if self.encoding == "affine":
            a, b = self.affine                    # per channel: q = round(a*x + b), clamp to int8
            q = np.clip(np.round(x.astype(np.float64) * a + b), -128, 127).astype(np.int8)
            v = q.view(np.uint8)
        elif self.encoding == "raw_uint8":
            v = x.astype(np.uint8)
        elif self.encoding == "int8_shift":
            v = (x.astype(np.int16) - 128).astype(np.int8).view(np.uint8)
        else:
            raise ValueError("unsupported input datatype %s" % self.io["idt"])
        return v.reshape(-1).tobytes()          # NHWC order == FINN folded stream order

    def encode_raw_tensor(self, arr):
        """Already-encoded tensor (e.g. golden input) -> bytes. Accepts NHWC or NCHW."""
        a = np.asarray(arr)
        a = a.reshape((-1,) + a.shape[-3:])[0]
        if a.shape == (3, 32, 32):
            a = a.transpose(1, 2, 0)
        return (np.round(a).astype(np.int64) & 0xFF).astype(np.uint8).reshape(-1).tobytes()

    def decode_output(self, raw):
        io = self.io
        wbytes = io["out_width"] // 8
        bits, epw = io["odt_bits"], io["out_elems_per_word"]
        mask = (1 << bits) - 1
        vals = []
        for w in range(io["out_words_per_image"]):
            word = int.from_bytes(raw[w * wbytes:(w + 1) * wbytes], "little")
            for e in range(epw):
                v = (word >> (e * bits)) & mask
                if io["odt_signed"] and v >> (bits - 1):
                    v -= 1 << bits
                vals.append(v)
        out = np.array(vals, dtype=np.int64)
        if str(io.get("odt", "")).upper().startswith("FLOAT") and bits == 32:
            out = out.astype(np.int64).astype(np.uint32).view(np.float32).astype(np.float64)
        return out

    def to_class(self, vals):
        return int(vals[0]) if vals.size == 1 else int(np.argmax(vals))

    # ---------------------------------------------------------- high level
    def classify(self, img_hwc_uint8):
        raw, cyc = self.run_bytes(self.encode_image(img_hwc_uint8))
        vals = self.decode_output(raw)
        return self.to_class(vals), cyc, vals

    def golden_check(self):
        gdir = os.path.join(self.build_dir, "golden")
        gin = os.path.join(gdir, "golden_input.npy")
        if not os.path.exists(gin):
            return {"status": "skipped (no golden input)"}
        raw, cyc = self.run_bytes(self.encode_raw_tensor(np.load(gin)))
        hw = self.decode_output(raw)
        hw_cls = self.to_class(hw)
        rep = {"hw_output": hw.tolist(), "hw_class": hw_cls, "latency_cycles": cyc, "references": {}}
        ok_all, n = True, 0
        for fn in sorted(os.listdir(gdir)):
            if fn == "golden_input.npy" or not fn.endswith(".npy"):
                continue
            ref = np.load(os.path.join(gdir, fn)).astype(np.float64).reshape(-1)
            if ref.size > hw.size and ref.size % hw.size == 0:   # batch of references: use image 0
                ref = ref[:hw.size]
            ref_cls = int(ref[0]) if ref.size == 1 else int(np.argmax(ref))
            e = {"class_match": ref_cls == hw_cls, "ref_class": ref_cls}
            if ref.size == hw.size:
                e["max_abs_diff"] = float(np.max(np.abs(ref - hw)))
                e["exact_match"] = e["max_abs_diff"] <= 1e-4 * max(1.0, float(np.max(np.abs(ref))))
            rep["references"][fn[:-4]] = e
            ok_all &= e["class_match"]
            n += 1
        rep["status"] = "PASS" if (n and ok_all) else ("NO_REFERENCE" if not n else "FAIL")
        return rep

    def evaluate(self, x, y, limit=None, progress=True):
        n = len(x) if limit is None else min(limit, len(x))
        preds = np.zeros(n, dtype=np.int64)
        lats = np.zeros(n, dtype=np.int64)
        t0 = time.time()
        for i in range(n):
            preds[i], lats[i], _ = self.classify(x[i])
            if progress and (i % 250 == 0 or i == n - 1):
                el = time.time() - t0
                acc = float(np.mean(preds[:i + 1] == y[:i + 1]))
                print("\r  %5d/%d  acc %.2f%%  %.1f img/s over UART  ETA %4.0fs" % (
                    i + 1, n, 100 * acc, (i + 1) / el, el / (i + 1) * (n - i - 1)), end="")
        if progress:
            print()
        return preds, lats, time.time() - t0

    def throughput(self, n_small=100, n_large=2000, img=None):
        """Steady-state on-chip throughput from two back-to-back replays."""
        if img is not None:
            self.classify(img)
        c1, m1, _ = self.bench(n_small)
        c2, m2, _ = self.bench(n_large)
        ii = (c2 - c1) / float(n_large - n_small)        # cycles per image (initiation interval)
        return {"n_small": n_small, "cycles_small": c1, "n_large": n_large, "cycles_large": c2,
                "cycles_per_image": ii, "fps": self.clk_hz / ii,
                "fps_incl_fill": n_large * self.clk_hz / c2,
                "latency_fill_cycles": c2 - n_large * ii, "mismatch": bool(m1 or m2)}


# ---------------------------------------------------------------------------
def load_cifar10_test(repo="."):
    with open(os.path.join(repo, CIFAR_DIR, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x), np.asarray(d[b"labels"], dtype=np.int64)


def confusion_matrix(y, p, n=10):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, np.clip(p, 0, n - 1)), 1)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--port", default="auto")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--n", type=int, default=100, help="images for the quick accuracy check")
    a = ap.parse_args()
    acc = ArtixFinn(a.build, a.port, a.baud)
    print("board:", acc.info)
    print("golden:", acc.golden_check()["status"])
    x, y = load_cifar10_test()
    p, lat, _ = acc.evaluate(x, y, limit=a.n)
    print("accuracy on %d images: %.2f%%" % (a.n, 100 * np.mean(p == y[:a.n])))
    print("latency: %.1f us" % (np.median(lat) / acc.clk_hz * 1e6))
    print("throughput:", acc.throughput(img=x[0]))


if __name__ == "__main__":
    main()
