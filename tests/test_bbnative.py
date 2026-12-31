"""The C++ frame decoder must give exactly what the Python decoder gives.

These tests decode the same bytes with both backends and compare every
output: main rows (bit-exact int64), slow and GPS frames, events, corrupt
frame counts and the clean-end flag. Inputs are the flight logs in
tests/data/blackbox, damaged copies of them, and synthetic logs whose
headers use every encoding and predictor the decoder supports.

Skipped when the extension is not built, unless FLIGHTDOC_REQUIRE_NATIVE=1
(CI sets that so a broken build cannot pass by skipping).
"""

import gzip
import os
import random

import numpy as np
import pytest

from flightdoc.formats import bbdecode as bb
from conftest import data

if not bb.NATIVE_AVAILABLE:
    if os.environ.get("FLIGHTDOC_REQUIRE_NATIVE", "") not in ("", "0"):
        raise ImportError("FLIGHTDOC_REQUIRE_NATIVE is set but flightdoc.formats._bbcore "
                          "did not import")
    pytest.skip("native decoder not built", allow_module_level=True)

LOGS = ["LOG00037.BFL.gz", "btfl_001.bbl.gz", "crashing-LOG00002.BFL.gz",
        "inav-LOG00004-first3MB.TXT.gz"]


@pytest.fixture
def both(monkeypatch):
    def run(raw):
        monkeypatch.setenv("FLIGHTDOC_PURE_PYTHON", "1")
        assert bb.backend() == "python"
        ref = bb.decode_bytes(raw)
        monkeypatch.delenv("FLIGHTDOC_PURE_PYTHON")
        assert bb.backend() == "native"
        return ref, bb.decode_bytes(raw)
    return run


def assert_same(ref, nat):
    assert len(ref) == len(nat)
    for a, b in zip(ref, nat):
        assert a.main_names == b.main_names
        assert a.main.dtype == b.main.dtype == np.int64
        assert a.main.shape == b.main.shape
        assert np.array_equal(a.main, b.main)
        assert a.slow == b.slow
        assert a.gps == b.gps
        # repr keeps int vs float and NaN payload differences visible
        assert repr(a.events) == repr(b.events)
        assert a.corrupt_frames == b.corrupt_frames
        assert a.clean_end == b.clean_end
        assert a.headers == b.headers


def _raw(name):
    return gzip.open(data("blackbox", name)).read()


@pytest.mark.parametrize("name", LOGS)
def test_real_logs_identical(both, name):
    ref, nat = both(_raw(name))
    assert sum(len(s.main) for s in ref) > 10_000
    assert_same(ref, nat)


def _mutate(raw: bytes, rng: random.Random) -> bytes:
    b = bytearray(raw)
    for _ in range(rng.randrange(1, 60)):
        op = rng.random()
        i = rng.randrange(len(b))
        if op < 0.5:
            b[i] = rng.randrange(256)                       # bit rot
        elif op < 0.7:
            del b[i:i + rng.randrange(1, 64)]               # lost bytes
        elif op < 0.85:
            j = rng.randrange(len(b))
            b[i:i] = b[j:j + rng.randrange(1, 300)]         # stale flash contents
        else:
            b[i:i] = bytes(rng.choice(b"IPSGHE\x00\xff") for _ in range(rng.randrange(1, 8)))
    return bytes(b[: rng.randrange(len(b) // 2, len(b) + 1)])


@pytest.mark.parametrize("seed", range(12))
def test_damaged_logs_identical(both, seed):
    rng = random.Random(seed)
    name = LOGS[seed % len(LOGS)]
    raw = _raw(name)
    # headers plus the first stretch of frames keeps the Python side quick
    start = raw.find(b"\nI") + 1 if seed % 3 else 0
    raw = raw[:max(start, 4096) + 150_000]
    ref, nat = both(_mutate(raw, rng))
    assert_same(ref, nat)


# ------------------------------------------------------------ synthetic logs
SIGNLESS_ENC = [bb.E_SVB, bb.E_UVB, bb.E_NEG14, bb.E_EDELTA_U, bb.E_EDELTA_S,
                bb.E_NULL, bb.E_EGAMMA_U, bb.E_EGAMMA_S]
GROUP_ENC = [bb.E_TAG8_8SVB, bb.E_TAG2_3S32, bb.E_TAG8_4S16]
SIDE_PRED = [bb.P_ZERO, bb.P_PREV, bb.P_STRAIGHT, bb.P_AVG2, bb.P_MINTHR, bb.P_MOTOR0,
             bb.P_HOME, bb.P_1500, bb.P_VBATREF, bb.P_LASTTIME, bb.P_MINMOTOR]


def _encodings(rng, n):
    out = []
    while len(out) < n:
        if rng.random() < 0.4:
            e = rng.choice(GROUP_ENC)
            out += [e] * rng.randrange(1, 9)
        else:
            out.append(rng.choice(SIGNLESS_ENC))
    return out[:n]


def _synthetic(seed: int) -> bytes:
    rng = random.Random(seed)
    nmain = rng.randrange(4, 18)
    names = ["loopIteration", "time", "motor[0]"] + [f"f{i}" for i in range(nmain)]
    n = len(names)
    # I frames: anything but STRAIGHT/AVG2, which need two previous rows
    i_pred = [0, 0, bb.P_MINMOTOR] + [rng.choice([p for p in SIDE_PRED if p not in (2, 3)]
                                                 + [bb.P_INC]) for _ in range(nmain)]
    i_enc = [bb.E_UVB, bb.E_UVB, bb.E_UVB] + _encodings(rng, nmain)
    p_pred = [bb.P_INC, bb.P_STRAIGHT, bb.P_PREV] + [rng.choice(SIDE_PRED + [bb.P_INC])
                                                     for _ in range(nmain)]
    p_enc = [bb.E_NULL, bb.E_SVB, bb.E_SVB] + _encodings(rng, nmain)
    signed = [rng.randrange(2) for _ in range(n)]

    def csv(v):
        return ",".join(str(x) for x in v)

    lines = [
        bb.LOG_START.decode()[:-1],
        f"Data version:{rng.choice([1, 2])}",
        f"I interval:{rng.choice([1, 4, 32, 64])}",
        "P interval:" + rng.choice(["1/1", "1/2", "2/3", "4", "1"]),
        f"minthrottle:{rng.randrange(1000, 1200)}",
        f"motorOutput:{rng.randrange(0, 1200)},2000",
        f"vbatref:{rng.randrange(0, 5000)}",
        "Field I name:" + ",".join(names),
        "Field I signed:" + csv(signed),
        "Field I predictor:" + csv(i_pred),
        "Field I encoding:" + csv(i_enc),
        "Field P predictor:" + csv(p_pred),
        "Field P encoding:" + csv(p_enc),
        "Field S name:flightModeFlags,stateFlags,failsafePhase,rxSignalReceived",
        "Field S signed:0,0,0,0",
        "Field S predictor:" + csv(rng.choice(SIDE_PRED) for _ in range(4)),
        "Field S encoding:" + csv(_encodings(rng, 4)),
        "Field H name:GPS_home[0],GPS_home[1]",
        "Field H signed:1,1",
        "Field H predictor:0,0",
        "Field H encoding:" + csv(rng.choice([bb.E_SVB, bb.E_UVB]) for _ in range(2)),
        "Field G name:time,GPS_numSat,GPS_coord[0],GPS_coord[1],GPS_altitude",
        "Field G signed:0,0,1,1,0",
        "Field G predictor:" + csv([bb.P_LASTTIME, 0, bb.P_HOME, bb.P_HOME,
                                    rng.choice(SIDE_PRED)]),
        "Field G encoding:" + csv(_encodings(rng, 5)),
    ]
    head = "".join(f"H {line}\n" for line in lines).encode()
    parser = bb._Parser(head, 0, len(head), 0)
    for line in lines:
        parser._header_line(line)
    return head + _frames(rng, parser)


def _uvb(v: int) -> bytes:
    out = bytearray()
    while True:
        if v < 0x80:
            out.append(v)
            return bytes(out)
        out.append((v & 0x7F) | 0x80)
        v >>= 7


def _svb(v: int) -> bytes:
    return _uvb(-2 * v - 1 if v < 0 else 2 * v)


def _op_bytes(rng, kind, idxs, enc, v1) -> bytes:
    """Random bytes for one field group, cut to what the decoder will consume."""
    cand = bytes(rng.randrange(0x40) if rng.random() < 0.7 else rng.randrange(256)
                 for _ in range(48))
    s = bb._Stream(cand, 0, len(cand))
    if kind == "one":
        {bb.E_SVB: s.svb, bb.E_UVB: s.uvb, bb.E_NEG14: s.uvb, bb.E_NULL: int,
         bb.E_EDELTA_U: s.elias_delta_u32, bb.E_EDELTA_S: s.elias_delta_u32,
         bb.E_EGAMMA_U: s.elias_gamma_u32, bb.E_EGAMMA_S: s.elias_gamma_u32}[enc]()
    elif kind == "t4":
        (bb._read_tag8_4s16_v1 if v1 else bb._read_tag8_4s16_v2)(s)
    elif kind == "t3":
        bb._read_tag2_3s32(s)
    elif kind == "t8":
        bb._read_tag8_8svb(s, len(idxs))
    assert not s.eof
    return cand[:s.pos]


def _event(rng, state) -> bytes:
    ev = rng.choice([0, 10, 11, 12, 13, 13, 14, 15, 20, 30, 30, 99])
    small = lambda: _uvb(rng.randrange(1 << rng.choice([4, 12, 32])))  # noqa: E731
    if ev == 0:
        return b"E\x00" + small()
    if ev in (10, 11):
        return b"E" + bytes([ev]) + bytes(rng.randrange(256) for _ in range(5 if ev == 10 else 4))
    if ev == 12:
        return b"E\x0c" + bytes(8)
    if ev == 13:
        if rng.random() < 0.5:
            return b"E\x0d" + bytes([rng.randrange(128, 256)]) + rng.randbytes(4)
        return b"E\x0d" + bytes([rng.randrange(128)]) + _svb(rng.randrange(-5000, 5000))
    if ev == 14:
        state["iter"] += rng.randrange(1, 100)
        state["time"] += rng.randrange(1, 100_000)
        return b"E\x0e" + _uvb(state["iter"]) + _uvb(state["time"])
    if ev == 15:
        return b"E\x0f" + small()
    if ev == 20:
        return b"E\x14" + bytes([rng.randrange(3)]) + _svb(rng.randrange(-99, 99)) + b"\x00\x00"
    if ev == 30:
        return b"E\x1e" + small() + small()
    return b"E\x63"  # unknown event id: the decoder must skip it


def _frames(rng, parser) -> bytes:
    """A mostly well-formed frame stream with damage mixed in.

    Field groups get random bytes sized by the reference stream readers;
    loopIteration and time are generated so that frames pass the decoder's
    sanity checks, so P-frame predictors run against decoded previous rows.
    """
    v1 = parser.data_version < 2
    comp = {k: parser._compile(k) for k in "IPGHS"}
    i_int, p_num, p_den = parser.i_interval, parser.p_num, parser.p_denom

    def should_have(idx):
        return (idx % i_int + p_num - 1) % p_den < p_num

    def body(ftype, skip=0):
        out = bytearray()
        for kind, idxs, enc in comp[ftype][3][skip:]:
            if kind != "inc":
                out += _op_bytes(rng, kind, idxs, enc, v1)
        return bytes(out)

    state = {"iter": 0, "time": 0}
    hist = []  # decoded time of the last two main frames, for P_STRAIGHT
    out = bytearray()
    for _ in range(rng.randrange(150, 900)):
        r = rng.random()
        if r < 0.12 or not hist:
            state["iter"] += rng.randrange(1, 40)
            state["time"] += rng.randrange(0, 5000)
            out += b"I" + _uvb(state["iter"]) + _uvb(state["time"]) + body("I", skip=2)
            hist = [state["time"], state["time"]]
        elif r < 0.75:
            k = state["iter"] + 1
            skipped = 0
            while not should_have(k) and skipped < bb.MAX_ITER_JUMP:
                skipped += 1
                k += 1
            state["iter"] += skipped + 1
            delta = rng.randrange(0, 40)
            t = delta + 2 * hist[-1] - hist[-2]
            out += b"P" + _svb(delta) + body("P", skip=2)
            hist = [hist[-1], t]
            state["time"] = t
        elif r < 0.82:
            out += b"S" + body("S")
        elif r < 0.88:
            out += b"G" + body("G")
        elif r < 0.9:
            out += b"H" + body("H")
        elif r < 0.96:
            out += _event(rng, state)
        else:
            # damage: noise, or a cut into the previous frame
            if rng.random() < 0.5 and out:
                del out[-rng.randrange(1, min(len(out), 20) + 1):]
            else:
                out += bytes(rng.choice(b"IPSGHE\x00\x80\xff") for _ in range(rng.randrange(1, 12)))
            hist = []  # the decoder may have dropped its history; restart with an I frame
    if rng.random() < 0.3:
        out += b"E\xffEnd of log\x00"
    return bytes(out)


@pytest.mark.parametrize("seed", range(40))
def test_synthetic_layouts_identical(both, seed):
    ref, nat = both(_synthetic(seed))
    assert_same(ref, nat)


def test_synthetic_logs_exercise_the_decoder(both):
    """Guard against the fuzz inputs degenerating into all-corrupt noise."""
    rows = side = events = 0
    for seed in range(40):
        ref, _ = both(_synthetic(seed))
        for s in ref:
            rows += len(s.main)
            side += len(s.slow) + len(s.gps)
            events += len(s.events)
    assert rows > 5000 and side > 1000 and events > 300


# ------------------------------------------------------------- fallback path
def test_unrepresentable_header_value_uses_python(both):
    raw = _raw("LOG00037.BFL.gz")
    # an I interval that does not fit in int64: the binding raises, Python decodes
    raw = raw.replace(b"H I interval:", b"H I interval:1" + b"0" * 30 + b"\nH x:", 1)
    ref, nat = both(raw)
    assert_same(ref, nat)


def test_declined_session_uses_python(both, monkeypatch):
    class Declines:
        calls = 0

        @classmethod
        def decode_frames(cls, *args):
            cls.calls += 1
            return None

    raw = _raw("btfl_001.bbl.gz")
    ref, _ = both(raw)
    monkeypatch.setattr(bb, "_bbcore", Declines)
    assert_same(ref, bb.decode_bytes(raw))
    assert Declines.calls == len(ref)


def test_env_var_keeps_native_out(monkeypatch):
    class Explodes:
        @staticmethod
        def decode_frames(*args):
            raise AssertionError("native decoder called")

    monkeypatch.setattr(bb, "_bbcore", Explodes)
    monkeypatch.setenv("FLIGHTDOC_PURE_PYTHON", "1")
    assert bb.backend() == "python"
    assert len(bb.decode_bytes(_raw("LOG00037.BFL.gz"))[0].main) > 0
