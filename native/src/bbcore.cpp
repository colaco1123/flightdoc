// Blackbox frame decoder. See bbcore.hpp; the reference implementation is
// flightdoc/formats/bbdecode.py and the comments here point at the Python
// rule each block mirrors.
#include "bbcore.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace bbcore {

namespace {

constexpr std::size_t kMaxFrameLen = 256;
constexpr int64_t kMaxTimeJumpUs = 10000000;
constexpr int64_t kMaxIterJump = 5000;
constexpr int64_t kLimit31 = int64_t(1) << 31;

inline bool is_marker(uint8_t c) {
    return c == 'I' || c == 'P' || c == 'G' || c == 'H' || c == 'E' || c == 'S';
}

// -1: not a frame marker, F_COUNT: event frame
inline int frame_index(uint8_t c) {
    switch (c) {
        case 'I': return F_I;
        case 'P': return F_P;
        case 'G': return F_G;
        case 'H': return F_H;
        case 'S': return F_S;
        case 'E': return F_COUNT;
        default: return -1;
    }
}

// Checked int64 arithmetic. Python ints are unbounded; when int64 would wrap
// we give up on the session so the Python decoder can produce the result.
struct Checked {
    bool overflow = false;

    int64_t add(int64_t a, int64_t b) {
        if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
            overflow = true;
            return 0;
        }
        return a + b;
    }
    int64_t sub(int64_t a, int64_t b) {
        if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) {
            overflow = true;
            return 0;
        }
        return a - b;
    }
    int64_t mul2(int64_t a) { return add(a, a); }
};

inline int64_t low32(int64_t v) {  // Python: v & 0xFFFFFFFF
    return static_cast<int64_t>(static_cast<uint32_t>(static_cast<uint64_t>(v)));
}

inline int64_t s32(int64_t v) {  // Python _s32
    return static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(v))));
}

inline int64_t py_mod(int64_t a, int64_t b) {  // Python a % b for b > 0
    int64_t r = a % b;
    return r < 0 ? r + b : r;
}

}  // namespace

// ------------------------------------------------------------------ Stream

uint32_t Stream::byte() {
    if (pos_ >= end_) {
        eof_ = true;
        return 0;
    }
    return d_[pos_++];
}

uint32_t Stream::uvb() {
    uint64_t result = 0;
    int shift = 0;
    for (int k = 0; k < 5; ++k) {
        if (pos_ >= end_) {
            eof_ = true;
            return 0;
        }
        const uint8_t c = d_[pos_++];
        result |= uint64_t(c & 0x7F) << shift;
        if (c < 128) return static_cast<uint32_t>(result);
        shift += 7;
    }
    return 0;  // more than 5 bytes: corrupt
}

int64_t Stream::svb() { return zigzag(uvb()); }

uint32_t Stream::bit() {
    if (bitcount_ == 0) {
        if (pos_ >= end_) {
            eof_ = true;
            return 0;
        }
        bitbuf_ = d_[pos_++];
        bitcount_ = 8;
    }
    --bitcount_;
    return (bitbuf_ >> bitcount_) & 1u;
}

uint64_t Stream::bits(int n) {
    uint64_t v = 0;
    for (int k = 0; k < n; ++k) v = (v << 1) | bit();
    return v;
}

// Both Elias readers can return up to 2^33 - 2, exactly like the Python code.
uint64_t Stream::elias_delta_u32() {
    int n = 0;
    while (n <= 32 && bit() == 0) {
        if (eof_) return 0;
        ++n;
    }
    if (eof_ || n > 32) return 0;
    const uint64_t length = ((uint64_t(1) << n) | bits(n)) - 1;
    if (length > 32) return 0;
    const uint64_t result = (uint64_t(1) << length) | bits(static_cast<int>(length));
    if (result == 0xFFFFFFFFull) return bit() == 0 ? 0xFFFFFFFEull : 0xFFFFFFFFull;
    return result - 1;
}

uint64_t Stream::elias_gamma_u32() {
    int n = 0;
    while (n <= 32 && bit() == 0) {
        if (eof_) return 0;
        ++n;
    }
    if (eof_ || n > 32) return 0;
    const uint64_t result = (uint64_t(1) << n) | bits(n);
    if (result == 0xFFFFFFFFull) return bit() == 0 ? 0xFFFFFFFEull : 0xFFFFFFFFull;
    return result - 1;
}

void Stream::tag2_3s32(int64_t out[3]) {
    uint32_t lead = byte();
    switch (lead >> 6) {
        case 0:
            out[0] = sext((lead >> 4) & 3, 2);
            out[1] = sext((lead >> 2) & 3, 2);
            out[2] = sext(lead & 3, 2);
            return;
        case 1: {
            const uint32_t b = byte();
            out[0] = sext(lead & 0xF, 4);
            out[1] = sext(b >> 4, 4);
            out[2] = sext(b & 0xF, 4);
            return;
        }
        case 2: {
            const uint32_t b1 = byte();
            const uint32_t b2 = byte();
            out[0] = sext(lead & 0x3F, 6);
            out[1] = sext(b1 & 0x3F, 6);
            out[2] = sext(b2 & 0x3F, 6);
            return;
        }
        default:
            for (int k = 0; k < 3; ++k) {
                switch (lead & 3) {
                    case 0:
                        out[k] = sext(byte(), 8);
                        break;
                    case 1: {
                        const uint32_t b1 = byte(), b2 = byte();
                        out[k] = sext(b1 | (b2 << 8), 16);
                        break;
                    }
                    case 2: {
                        const uint32_t b1 = byte(), b2 = byte(), b3 = byte();
                        out[k] = sext(b1 | (b2 << 8) | (b3 << 16), 24);
                        break;
                    }
                    default: {
                        const uint64_t b1 = byte(), b2 = byte(), b3 = byte(), b4 = byte();
                        out[k] = sext(b1 | (b2 << 8) | (b3 << 16) | (b4 << 24), 32);
                        break;
                    }
                }
                lead >>= 2;
            }
            return;
    }
}

void Stream::tag8_4s16_v1(int64_t out[4]) {
    uint32_t sel = byte();
    out[0] = out[1] = out[2] = out[3] = 0;
    int i = 0;
    while (i < 4) {
        switch (sel & 3) {
            case 1: {
                const uint32_t c = byte();
                out[i] = sext(c & 0xF, 4);
                ++i;
                sel >>= 2;
                if (i < 4) out[i] = sext(c >> 4, 4);
                break;
            }
            case 2:
                out[i] = sext(byte(), 8);
                break;
            case 3: {
                const uint32_t c1 = byte(), c2 = byte();
                out[i] = sext(c1 | (c2 << 8), 16);
                break;
            }
            default:
                break;
        }
        sel >>= 2;
        ++i;
    }
}

void Stream::tag8_4s16_v2(int64_t out[4]) {
    uint32_t sel = byte();
    out[0] = out[1] = out[2] = out[3] = 0;
    bool nibble = false;
    uint32_t buf = 0;
    for (int i = 0; i < 4; ++i) {
        switch (sel & 3) {
            case 1:
                if (!nibble) {
                    buf = byte();
                    out[i] = sext(buf >> 4, 4);
                    nibble = true;
                } else {
                    out[i] = sext(buf & 0xF, 4);
                    nibble = false;
                }
                break;
            case 2:
                if (!nibble) {
                    out[i] = sext(byte(), 8);
                } else {
                    const uint32_t c1 = (buf << 4) & 0xFF;
                    buf = byte();
                    out[i] = sext(c1 | (buf >> 4), 8);
                }
                break;
            case 3:
                if (!nibble) {
                    const uint32_t c1 = byte(), c2 = byte();
                    out[i] = sext((c1 << 8) | c2, 16);
                } else {
                    const uint32_t c1 = byte(), c2 = byte();
                    out[i] = sext(((buf << 12) | (c1 << 4) | (c2 >> 4)) & 0xFFFF, 16);
                    buf = c2;
                }
                break;
            default:
                break;
        }
        sel >>= 2;
    }
}

void Stream::tag8_8svb(int count, int64_t out[8]) {
    if (count == 1) {
        out[0] = svb();
        return;
    }
    uint32_t header = byte();
    for (int k = 0; k < 8; ++k) {
        out[k] = (header & 1) ? svb() : 0;
        header >>= 1;
    }
}

// ---------------------------------------------------------------- validate

Status validate(const Config& cfg) {
    const FrameSpec& I = cfg.frames[F_I];
    const int64_t nfields = static_cast<int64_t>(I.fields());
    if (!I.present || nfields == 0) return Status::Unsupported;
    if (cfg.it_idx < 0 || cfg.it_idx >= nfields) return Status::Unsupported;
    if (cfg.time_idx < 0 || cfg.time_idx >= nfields) return Status::Unsupported;
    if (cfg.i_interval < 1 || cfg.i_interval > kLimit31) return Status::Unsupported;
    if (cfg.p_denom < 1 || cfg.p_denom > kLimit31) return Status::Unsupported;
    if (cfg.p_num < -kLimit31 || cfg.p_num > kLimit31) return Status::Unsupported;

    for (int f = 0; f < F_COUNT; ++f) {
        const FrameSpec& spec = cfg.frames[f];
        if (!spec.present) continue;
        const int64_t n = static_cast<int64_t>(spec.fields());
        if (spec.is_signed.size() != spec.predictor.size()) return Status::Unsupported;
        // P frames are decoded into a row as wide as the I frame
        if (f == F_P && n > nfields) return Status::Unsupported;
        for (int64_t i = 0; i < n; ++i) {
            const int p = spec.predictor[i];
            // Python indexes cur[motor0] directly; out of range raises there
            // (P frames decode into a row nfields wide)
            const int64_t width = f == F_P ? nfields : n;
            if (p == P_MOTOR0 && cfg.motor0 >= width) return Status::Unsupported;
            // An I frame has no second previous row; Python raises on these
            if (f == F_I && (p == P_STRAIGHT || p == P_AVG2)) return Status::Unsupported;
        }
        for (const Op& op : spec.ops) {
            if (op.first < 0 || op.count < 1 || op.first + op.count > n) return Status::Unsupported;
            switch (op.kind) {
                case OpKind::Inc:
                    if (op.count != 1) return Status::Unsupported;
                    break;
                case OpKind::One:
                    if (op.count != 1) return Status::Unsupported;
                    switch (op.encoding) {
                        case E_SVB: case E_UVB: case E_NEG14: case E_NULL:
                        case E_EDELTA_U: case E_EDELTA_S: case E_EGAMMA_U: case E_EGAMMA_S:
                            break;
                        default:
                            return Status::Unsupported;
                    }
                    break;
                case OpKind::Tag8_4S16:
                    if (op.count > 4) return Status::Unsupported;
                    break;
                case OpKind::Tag2_3S32:
                    if (op.count > 3) return Status::Unsupported;
                    break;
                case OpKind::Tag8_8SVB:
                    if (op.count > 8) return Status::Unsupported;
                    break;
                default:
                    return Status::Unsupported;
            }
        }
    }
    if (cfg.g_time_idx >= 0 && cfg.g_time_idx >= static_cast<int64_t>(cfg.frames[F_G].fields()))
        return Status::Unsupported;
    const int64_t nh = static_cast<int64_t>(cfg.frames[F_H].fields());
    if (cfg.home_idx0 >= nh || cfg.home_idx1 >= nh) return Status::Unsupported;
    return Status::Ok;
}

// ------------------------------------------------------------------ decode

namespace {

struct Decoder {
    const uint8_t* data;
    std::size_t end;
    const Config& cfg;
    Result& out;
    Stream s;
    Checked ck;

    std::size_t nfields;
    std::vector<int64_t> cur;
    int64_t prev_row = -1, prev2_row = -1;  // rows in out.main, -1 = None
    bool valid = false;
    bool have_last_iter = false;
    int64_t last_iter = 0;
    int64_t last_time = -1;
    int64_t rollover[2] = {0, 0};
    int64_t last_gps_time = -1;
    int64_t home[2] = {0, 0};

    Decoder(const uint8_t* d, std::size_t pos, std::size_t e, const Config& c, Result& r)
        : data(d), end(e), cfg(c), out(r), s(d, pos, e), nfields(c.frames[F_I].fields()) {
        std::size_t widest = 0;
        for (const FrameSpec& f : cfg.frames) widest = std::max(widest, f.fields());
        cur.assign(std::max(widest, nfields), 0);
    }

    const int64_t* row(int64_t r) const {
        return r < 0 ? nullptr : out.main.data() + static_cast<std::size_t>(r) * nfields;
    }

    // Python: should_have(idx)
    bool should_have(int64_t idx) const {
        const int64_t a = py_mod(idx, cfg.i_interval) + cfg.p_num - 1;
        return py_mod(a, cfg.p_denom) < cfg.p_num;
    }

    // Python: decode(ftype, cur, pv, pv2, skipped)
    void decode(const FrameSpec& spec, const int64_t* pv, const int64_t* pv2, int64_t skipped) {
        const int64_t* prev = row(prev_row);  // P_LASTTIME reads the main stream's prev
        int64_t raw[8];
        for (const Op& op : spec.ops) {
            if (op.kind == OpKind::Inc) {
                const int i = op.first;
                cur[i] = ck.add(skipped + 1, pv ? pv[i] : 0);
                continue;
            }
            s.align();
            switch (op.kind) {
                case OpKind::One:
                    switch (op.encoding) {
                        case E_SVB: raw[0] = s.svb(); break;
                        case E_UVB: raw[0] = s.uvb(); break;
                        case E_NEG14: raw[0] = -sext(s.uvb() & 0x3FFF, 14); break;
                        case E_NULL: raw[0] = 0; break;
                        case E_EDELTA_U: raw[0] = static_cast<int64_t>(s.elias_delta_u32()); break;
                        case E_EDELTA_S: raw[0] = zigzag(s.elias_delta_u32()); break;
                        case E_EGAMMA_U: raw[0] = static_cast<int64_t>(s.elias_gamma_u32()); break;
                        default: raw[0] = zigzag(s.elias_gamma_u32()); break;  // E_EGAMMA_S
                    }
                    break;
                case OpKind::Tag8_4S16:
                    if (cfg.tag8_4s16_v1) s.tag8_4s16_v1(raw); else s.tag8_4s16_v2(raw);
                    break;
                case OpKind::Tag2_3S32:
                    s.tag2_3s32(raw);
                    break;
                default:
                    s.tag8_8svb(op.count, raw);
                    break;
            }
            for (int k = 0; k < op.count; ++k) {
                const int i = op.first + k;
                int64_t v = raw[k];
                switch (spec.predictor[i]) {
                    case P_PREV:
                        if (pv) v = ck.add(v, pv[i]);
                        break;
                    case P_STRAIGHT:
                        if (pv) v = ck.add(v, ck.sub(ck.mul2(pv[i]), pv2[i]));
                        break;
                    case P_AVG2:
                        // C division truncates toward zero, as _c_div2 does
                        if (pv) v = ck.add(v, ck.add(pv[i], pv2[i]) / 2);
                        break;
                    case P_MINMOTOR: v = ck.add(v, cfg.motor_low); break;
                    case P_MINTHR: v = ck.add(v, cfg.minthrottle); break;
                    case P_1500: v = ck.add(v, 1500); break;
                    case P_MOTOR0:
                        if (cfg.motor0 >= 0) v = ck.add(v, cur[cfg.motor0]);
                        break;
                    case P_VBATREF: v = ck.add(v, cfg.vbatref); break;
                    case P_LASTTIME:
                        if (prev) v = ck.add(v, prev[cfg.time_idx]);
                        break;
                    case P_HOME: v = ck.add(v, home[0]); break;
                    case P_HOME1: v = ck.add(v, home[1]); break;
                    default: break;  // P_ZERO, and anything Python leaves alone
                }
                if (op.kind == OpKind::One) v = spec.is_signed[i] ? s32(v) : low32(v);
                cur[i] = v;
            }
        }
        s.align();
    }

    // Python: fix_time(t, which, last)
    int64_t fix_time(int64_t t, int which, int64_t last) {
        if (last >= 0) {
            const uint64_t diff = (static_cast<uint64_t>(t) - static_cast<uint64_t>(last)) & 0xFFFFFFFFull;
            if (low32(t) < low32(last) && diff < static_cast<uint64_t>(kMaxTimeJumpUs))
                rollover[which] = ck.add(rollover[which], int64_t(1) << 32);
        }
        return ck.add(low32(t), rollover[which]);
    }

    // Python: parse_event(); false means it returned None
    bool parse_event(Event& ev) {
        ev = Event{};
        ev.id = static_cast<int32_t>(s.byte());
        switch (ev.id) {
            case EV_SYNC_BEEP:
                ev.v[0] = ck.add(s.uvb(), rollover[0]);
                return true;
            case EV_AUTOTUNE_START:
                for (int k = 0; k < 5; ++k) ev.v[k] = s.byte();
                return true;
            case EV_AUTOTUNE_RESULT:
                for (int k = 0; k < 4; ++k) ev.v[k] = s.byte();
                return true;
            case EV_AUTOTUNE_TARGETS:
                for (int k = 0; k < 8; ++k) s.byte();
                return true;
            case EV_GTUNE_RESULT:
                ev.v[0] = s.byte();
                ev.v[1] = s.svb();
                s.byte();
                s.byte();
                return true;
            case EV_INFLIGHT_ADJ: {
                const uint32_t fn = s.byte();
                ev.v[0] = fn & 0x7F;
                if (fn > 127) {
                    uint32_t bitsf = 0;
                    for (int k = 0; k < 4; ++k) bitsf |= s.byte() << (8 * k);
                    ev.v[1] = bitsf;  // the wrapper unpacks the float32
                    ev.flag = 1;
                } else {
                    ev.v[1] = s.svb();
                }
                return true;
            }
            case EV_LOGGING_RESUME:
                ev.v[0] = s.uvb();
                ev.v[1] = ck.add(s.uvb(), rollover[0]);
                return true;
            case EV_DISARM:
                ev.v[0] = s.uvb();
                return true;
            case EV_FLIGHT_MODE:
                ev.v[0] = s.uvb();
                ev.v[1] = s.uvb();
                return true;
            case EV_LOG_END: {
                static const char kEnd[] = "End of log";
                char msg[11];
                for (char& c : msg) c = static_cast<char>(s.byte());
                return std::memcmp(msg, kEnd, 10) == 0;
            }
            default:
                return false;
        }
    }

    bool in_window(int64_t it, int64_t tm) {
        return last_iter <= it && it < ck.add(last_iter, kMaxIterJump) &&
               last_time <= tm && tm < ck.add(last_time, kMaxTimeJumpUs);
    }

    void push_row() {
        out.main.insert(out.main.end(), cur.begin(), cur.begin() + nfields);
        ++out.rows;
    }

    Status run() {
        const std::size_t nG = cfg.frames[F_G].fields();
        const std::size_t nS = cfg.frames[F_S].fields();
        // rough guess: main frames are usually 10 to 40 bytes
        out.main.reserve(((end - s.pos()) / 16 + 16) * nfields);

        while (true) {
            if (ck.overflow) return Status::Overflow;
            if (s.pos() >= end) break;
            const std::size_t frame_start = s.pos();
            const uint8_t marker = data[frame_start];
            s.set_pos(frame_start + 1);
            s.clear_eof();
            const int fi = frame_index(marker);
            if (fi < 0 || (fi != F_COUNT && !cfg.frames[fi].present)) {
                valid = false;
                continue;
            }

            bool have_event = false;
            Event ev;
            if (fi == F_I) {
                std::fill(cur.begin(), cur.begin() + nfields, 0);
                decode(cfg.frames[F_I], row(prev_row), nullptr, 0);
            } else if (fi == F_P) {
                int64_t skipped = 0;
                if (have_last_iter) {
                    int64_t k = last_iter + 1;
                    while (!should_have(k) && skipped < kMaxIterJump) {
                        ++skipped;
                        ++k;
                    }
                }
                std::fill(cur.begin(), cur.begin() + nfields, 0);
                decode(cfg.frames[F_P], valid ? row(prev_row) : nullptr,
                       valid ? row(prev2_row) : nullptr, skipped);
            } else if (fi != F_COUNT) {
                std::fill(cur.begin(), cur.begin() + cfg.frames[fi].fields(), 0);
                decode(cfg.frames[fi], nullptr, nullptr, 0);
            } else {
                have_event = parse_event(ev);
            }
            if (ck.overflow) return Status::Overflow;

            if (fi == F_COUNT && have_event && ev.id == EV_LOG_END && !s.eof()) {
                Event end_ev{};
                end_ev.time = std::max<int64_t>(last_time, 0);
                end_ev.id = EV_LOG_END;
                out.events.push_back(end_ev);
                out.clean_end = true;
                break;
            }

            const std::size_t frame_end = s.pos();
            const bool at_end = s.pos() >= end;
            const bool next_ok = (at_end && !s.eof()) || (!at_end && is_marker(data[s.pos()]));
            if (frame_end - frame_start > kMaxFrameLen || !next_ok || s.eof()) {
                ++out.corrupt;
                valid = false;
                prev_row = prev2_row = -1;
                s.set_pos(frame_start + 1);
                continue;
            }

            if (fi == F_I || fi == F_P) {
                const int ti = cfg.time_idx;
                cur[ti] = fix_time(cur[ti], 0, last_time);
                const int64_t it = low32(cur[cfg.it_idx]);
                const int64_t tm = cur[ti];
                if (fi == F_I) {
                    valid = !have_last_iter || in_window(it, tm);
                    if (!valid) prev_row = prev2_row = -1;
                } else if (valid) {
                    if (!in_window(it, tm)) {
                        valid = false;
                        prev_row = prev2_row = -1;
                    }
                }
                if (ck.overflow) return Status::Overflow;
                if (valid) {
                    have_last_iter = true;
                    last_iter = it;
                    last_time = tm;
                    push_row();
                    const int64_t r = static_cast<int64_t>(out.rows) - 1;
                    if (fi == F_I) {
                        prev_row = prev2_row = r;
                    } else {
                        prev2_row = prev_row;
                        prev_row = r;
                    }
                }
            } else if (!valid && have_last_iter) {
                // side frames are trusted only while the main stream is in sync
                continue;
            } else if (fi == F_H) {
                if (cfg.home_idx0 >= 0) home[0] = cur[cfg.home_idx0];
                if (cfg.home_idx1 >= 0) home[1] = cur[cfg.home_idx1];
            } else if (fi == F_G) {
                int64_t t;
                if (cfg.g_time_idx >= 0) {
                    const int gi = cfg.g_time_idx;
                    cur[gi] = fix_time(cur[gi], 1, last_gps_time);
                    last_gps_time = cur[gi];
                    t = cur[gi];
                } else {
                    t = std::max<int64_t>(last_time, 0);
                }
                out.gps_time.push_back(t);
                out.gps.insert(out.gps.end(), cur.begin(), cur.begin() + nG);
            } else if (fi == F_S) {
                out.slow_time.push_back(std::max<int64_t>(last_time, 0));
                out.slow.insert(out.slow.end(), cur.begin(), cur.begin() + nS);
            } else {  // event
                if (!have_event) continue;
                if (ev.id == EV_LOGGING_RESUME) {
                    have_last_iter = true;
                    last_iter = ev.v[0];
                    last_time = ev.v[1];
                }
                if (ev.id == EV_SYNC_BEEP) ev.time = ev.v[0];
                else if (ev.id == EV_LOGGING_RESUME) ev.time = ev.v[1];
                else ev.time = std::max<int64_t>(last_time, 0);
                out.events.push_back(ev);
            }
        }
        return ck.overflow ? Status::Overflow : Status::Ok;
    }
};

}  // namespace

Status decode_frames(const uint8_t* data, std::size_t pos, std::size_t end,
                     const Config& cfg, Result& out) {
    out = Result{};
    const Status st = validate(cfg);
    if (st != Status::Ok) return st;
    if (pos > end) return Status::Unsupported;
    Decoder dec(data, pos, end, cfg, out);
    return dec.run();
}

}  // namespace bbcore
