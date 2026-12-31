// Unit tests for the blackbox frame decoder core. No framework: each CHECK
// prints the failing line and the run exits non-zero if anything failed.
#include "bbcore.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace bbcore;

static int g_failed = 0;
static int g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failed;                                                         \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                       \
    } while (0)

#define CHECK_EQ(a, b)                                                          \
    do {                                                                        \
        ++g_checks;                                                             \
        const long long va_ = static_cast<long long>(a);                        \
        const long long vb_ = static_cast<long long>(b);                        \
        if (va_ != vb_) {                                                       \
            ++g_failed;                                                         \
            std::fprintf(stderr, "%s:%d: %s == %s failed (%lld vs %lld)\n", __FILE__, __LINE__, \
                         #a, #b, va_, vb_);                                     \
        }                                                                       \
    } while (0)

using Bytes = std::vector<uint8_t>;

static Stream stream(const Bytes& b) { return Stream(b.data(), 0, b.size()); }

// ------------------------------------------------------------- bit writer
struct BitWriter {
    Bytes out;
    int used = 8;
    void bit(int b) {
        if (used == 8) {
            out.push_back(0);
            used = 0;
        }
        if (b) out.back() |= static_cast<uint8_t>(0x80 >> used);
        ++used;
    }
    void bits(uint64_t v, int n) {
        for (int k = n - 1; k >= 0; --k) bit(static_cast<int>((v >> k) & 1));
    }
};

static int bit_length(uint64_t v) {
    int n = 0;
    while (v) {
        ++n;
        v >>= 1;
    }
    return n;
}

static Bytes elias_gamma(uint64_t value) {
    BitWriter w;
    const uint64_t r = value + 1;
    const int n = bit_length(r) - 1;
    for (int k = 0; k < n; ++k) w.bit(0);
    w.bits(r, n + 1);
    return w.out;
}

static Bytes elias_delta(uint64_t value) {
    BitWriter w;
    const uint64_t r = value + 1;
    const int len = bit_length(r) - 1;
    const uint64_t lv = static_cast<uint64_t>(len) + 1;
    const int n = bit_length(lv) - 1;
    for (int k = 0; k < n; ++k) w.bit(0);
    w.bits(lv, n + 1);
    w.bits(r, len);  // low `len` bits, the leading 1 is implied
    return w.out;
}

static void put_uvb(Bytes& b, uint64_t v) {
    while (v >= 0x80) {
        b.push_back(static_cast<uint8_t>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    b.push_back(static_cast<uint8_t>(v));
}

static void put_svb(Bytes& b, int64_t v) {
    put_uvb(b, v < 0 ? static_cast<uint64_t>(-2 * v - 1) : static_cast<uint64_t>(2 * v));
}

// ----------------------------------------------------------- stream tests
static void test_varints() {
    CHECK_EQ(stream({0x7F}).uvb(), 127);
    CHECK_EQ(stream({0x80, 0x01}).uvb(), 128);
    CHECK_EQ(stream({0xFF, 0xFF, 0xFF, 0xFF, 0x0F}).uvb(), 0xFFFFFFFFu);
    const int64_t zz[] = {0, -1, 1, -2, 2};
    for (int v = 0; v < 5; ++v) CHECK_EQ(stream({static_cast<uint8_t>(v)}).svb(), zz[v]);
    // high bits beyond 32 are dropped, as Python's & 0xFFFFFFFF does
    CHECK_EQ(stream({0xFF, 0xFF, 0xFF, 0xFF, 0x7F}).uvb(), 0xFFFFFFFFu);
    CHECK_EQ(stream({0xFE, 0xFF, 0xFF, 0xFF, 0x0F}).svb(), std::numeric_limits<int32_t>::max());
    CHECK_EQ(stream({0xFF, 0xFF, 0xFF, 0xFF, 0x0F}).svb(), std::numeric_limits<int32_t>::min());
}

static void test_truncated_and_overlong_varints() {
    Bytes b{0x80};
    Stream s = stream(b);
    CHECK_EQ(s.uvb(), 0);
    CHECK(s.eof());
    Bytes overlong{0x80, 0x80, 0x80, 0x80, 0x80, 0x01};
    Stream o = stream(overlong);
    CHECK_EQ(o.uvb(), 0);
    CHECK(!o.eof());
    CHECK_EQ(o.pos(), 5);  // five bytes consumed, like the Python reader
}

static void test_sext_and_zigzag() {
    CHECK_EQ(sext(0x3, 2), -1);
    CHECK_EQ(sext(0x1, 2), 1);
    CHECK_EQ(sext(0x8, 4), -8);
    CHECK_EQ(sext(0xFFFF, 16), -1);
    CHECK_EQ(sext(0x80000000u, 32), std::numeric_limits<int32_t>::min());
    CHECK_EQ(zigzag(0), 0);
    CHECK_EQ(zigzag(5), -3);
    CHECK_EQ(zigzag((uint64_t(1) << 33) - 2), (int64_t(1) << 32) - 1);
}

static void test_tag2_3s32() {
    int64_t v[3];
    Bytes a{0b00011110};
    stream(a).tag2_3s32(v);
    CHECK_EQ(v[0], 1); CHECK_EQ(v[1], -1); CHECK_EQ(v[2], -2);
    Bytes b{0b01000111, 0xF8};
    stream(b).tag2_3s32(v);
    CHECK_EQ(v[0], 7); CHECK_EQ(v[1], -1); CHECK_EQ(v[2], -8);
    Bytes c{0b10111111, 0x01, 0x20};
    stream(c).tag2_3s32(v);
    CHECK_EQ(v[0], -1); CHECK_EQ(v[1], 1); CHECK_EQ(v[2], -32);
    // selector 3 with field widths 8, 16 and 8 bits
    Bytes d{0b11000100, 0xFF, 0x34, 0x12, 0x05};
    stream(d).tag2_3s32(v);
    CHECK_EQ(v[0], -1); CHECK_EQ(v[1], 0x1234); CHECK_EQ(v[2], 5);
    // 24 and 32 bit widths
    Bytes e{0b11001110, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80, 0x7F};
    stream(e).tag2_3s32(v);
    CHECK_EQ(v[0], -8388608); CHECK_EQ(v[1], std::numeric_limits<int32_t>::min()); CHECK_EQ(v[2], 127);
}

static void test_tag8_4s16() {
    int64_t v[4];
    // v2: 4-bit, 4-bit, 8-bit, zero
    Bytes a{0b00100101, 0x3F, 0x80};
    stream(a).tag8_4s16_v2(v);
    CHECK_EQ(v[0], 3); CHECK_EQ(v[1], -1); CHECK_EQ(v[2], -128); CHECK_EQ(v[3], 0);
    // v2 with a nibble left over before a 16-bit field
    Bytes b{0b00001101, 0x1A, 0xBC, 0xDE};
    Stream sb = stream(b);
    sb.tag8_4s16_v2(v);
    CHECK_EQ(v[0], 1); CHECK_EQ(v[1], sext(0xABCD, 16)); CHECK_EQ(v[2], 0); CHECK_EQ(v[3], 0);
    CHECK_EQ(sb.pos(), 4);
    // v1: a 4-bit pair fills two fields from one byte, then a 16-bit field
    Bytes c{0b11000001, 0x2F, 0x34, 0x12};
    stream(c).tag8_4s16_v1(v);
    CHECK_EQ(v[0], -1); CHECK_EQ(v[1], 2); CHECK_EQ(v[2], 0); CHECK_EQ(v[3], 0x1234);
}

static void test_tag8_8svb() {
    int64_t v[8];
    Bytes a{0b101, 0x02, 0x03};
    stream(a).tag8_8svb(3, v);
    CHECK_EQ(v[0], 1); CHECK_EQ(v[1], 0); CHECK_EQ(v[2], -2);
    Bytes b{0x05};  // a lone field has no header byte
    Stream sb = stream(b);
    sb.tag8_8svb(1, v);
    CHECK_EQ(v[0], -3);
    CHECK_EQ(sb.pos(), 1);
}

static void test_elias() {
    for (uint64_t value : {0ull, 1ull, 2ull, 7ull, 100ull, 65535ull, 1234567ull, 0xFFFFFFFDull}) {
        Bytes g = elias_gamma(value);
        CHECK_EQ(stream(g).elias_gamma_u32(), value);
        Bytes d = elias_delta(value);
        CHECK_EQ(stream(d).elias_delta_u32(), value);
    }
    // the 0xFFFFFFFE / 0xFFFFFFFF escape takes one extra bit
    BitWriter w;
    for (int k = 0; k < 31; ++k) w.bit(0);
    w.bits(0xFFFFFFFFull, 32);
    w.bit(1);
    CHECK_EQ(stream(w.out).elias_gamma_u32(), 0xFFFFFFFFull);
    // all zero bits run out the stream
    Bytes zeros(2, 0);
    Stream z = stream(zeros);
    CHECK_EQ(z.elias_gamma_u32(), 0);
    CHECK(z.eof());
}

// ----------------------------------------------------------- frame tests
// I/P layout: loopIteration, time, a, b
static Config simple_config() {
    Config c;
    FrameSpec& I = c.frames[F_I];
    I.present = true;
    I.predictor = {P_ZERO, P_ZERO, P_ZERO, P_ZERO};
    I.is_signed = {0, 0, 1, 1};
    I.ops = {{OpKind::One, E_UVB, 0, 1}, {OpKind::One, E_UVB, 1, 1},
             {OpKind::One, E_SVB, 2, 1}, {OpKind::One, E_SVB, 3, 1}};
    FrameSpec& P = c.frames[F_P];
    P.present = true;
    P.predictor = {P_INC, P_STRAIGHT, P_PREV, P_AVG2};
    P.is_signed = {0, 0, 1, 1};
    P.ops = {{OpKind::Inc, -1, 0, 1}, {OpKind::One, E_SVB, 1, 1},
             {OpKind::Tag8_8SVB, -1, 2, 2}};
    c.i_interval = 32;
    c.it_idx = 0;
    c.time_idx = 1;
    return c;
}

static void put_i(Bytes& b, uint32_t it, uint32_t t, int64_t a, int64_t c) {
    b.push_back('I');
    put_uvb(b, it);
    put_uvb(b, t);
    put_svb(b, a);
    put_svb(b, c);
}

static void put_p(Bytes& b, int64_t dt, int64_t da, int64_t db) {
    b.push_back('P');
    put_svb(b, dt);
    b.push_back(0x03);  // both tag8_8svb fields present
    put_svb(b, da);
    put_svb(b, db);
}

static void test_i_and_p_frames() {
    Config cfg = simple_config();
    Bytes log;
    put_i(log, 10, 1000, -5, 7);
    put_p(log, 3, 2, -1);
    put_p(log, 1, 2, 4);
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    CHECK_EQ(r.rows, 3);
    CHECK_EQ(r.corrupt, 0);
    CHECK(!r.clean_end);
    const std::vector<int64_t> want = {
        10, 1000, -5, 7,
        11, 1003, -3, -1 + (7 + 7) / 2,   // time: 3 + 2*1000 - 1000
        12, 1007, -1, 4 + (6 + 7) / 2,    // time: 1 + 2*1003 - 1000
    };
    CHECK(r.main == want);
}

static void test_avg2_truncates_toward_zero() {
    Config cfg = simple_config();
    Bytes log;
    put_i(log, 1, 50, 0, -3);
    put_p(log, 1, 0, 0);  // b = 0 + (-3 + -3) / 2 = -3
    put_p(log, 1, 0, 0);  // b = 0 + (-3 + -3) / 2 = -3
    put_i(log, 3, 60, 0, -4);
    put_p(log, 1, 0, 1);  // b = 1 + (-4 + -4) / 2 = -3
    put_p(log, 1, 0, 0);  // b = 0 + (-3 + -4) / 2 = -3 (C rounding; Python // would give -4)
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    CHECK_EQ(r.rows, 6);
    CHECK_EQ(r.main[5 * 4 + 3], -3);
}

static void test_skipped_iterations() {
    // "P interval: 1/2" logs every other loop, so each P frame advances
    // loopIteration by 2
    Config cfg = simple_config();
    cfg.p_num = 1;
    cfg.p_denom = 2;
    Bytes log;
    put_i(log, 0, 0, 0, 0);
    put_p(log, 1, 0, 0);
    put_p(log, 1, 0, 0);
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    CHECK_EQ(r.rows, 3);
    CHECK_EQ(r.main[4], 2);
    CHECK_EQ(r.main[8], 4);
}

static void test_corruption_resyncs() {
    Config cfg = simple_config();
    Bytes log;
    put_i(log, 10, 1000, 1, 1);
    log.push_back(0x55);  // junk byte that is not a frame marker
    put_i(log, 12, 1010, 2, 2);
    put_p(log, 1, 1, 1);
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    // the first I frame is followed by junk, so it is rejected as corrupt
    CHECK_EQ(r.corrupt, 1);
    CHECK_EQ(r.rows, 2);
    CHECK_EQ(r.main[0], 12);
}

static void test_log_end_and_events() {
    Config cfg = simple_config();
    Bytes log;
    put_i(log, 10, 1000, 1, 1);
    log.push_back('E');
    log.push_back(EV_FLIGHT_MODE);
    put_uvb(log, 5);
    put_uvb(log, 1);
    log.push_back('E');
    log.push_back(EV_DISARM);
    put_uvb(log, 4);
    const char end[] = "End of log";
    log.push_back('E');
    log.push_back(EV_LOG_END);
    log.insert(log.end(), end, end + 10);
    log.push_back(0);
    log.push_back('I');  // anything after the end marker is ignored
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    CHECK(r.clean_end);
    CHECK_EQ(r.events.size(), 3);
    CHECK_EQ(r.events[0].id, EV_FLIGHT_MODE);
    CHECK_EQ(r.events[0].v[0], 5);
    CHECK_EQ(r.events[0].v[1], 1);
    CHECK_EQ(r.events[0].time, 1000);
    CHECK_EQ(r.events[1].id, EV_DISARM);
    CHECK_EQ(r.events[1].v[0], 4);
    CHECK_EQ(r.events[2].id, EV_LOG_END);
}

static void test_time_rollover() {
    Config cfg = simple_config();
    Bytes log;
    put_i(log, 1, 0xFFFFFF00u, 0, 0);
    put_i(log, 2, 0x00000010u, 0, 0);
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Ok);
    CHECK_EQ(r.rows, 2);
    CHECK_EQ(r.main[5], (int64_t(1) << 32) + 0x10);
}

static void test_frame_length_limit() {
    // A frame may be at most 256 bytes including its marker.
    for (int fillers : {253, 254}) {
        Config c;
        FrameSpec& I = c.frames[F_I];
        I.present = true;
        const int n = 2 + fillers;
        I.predictor.assign(n, P_ZERO);
        I.is_signed.assign(n, 0);
        for (int i = 0; i < n; ++i) I.ops.push_back({OpKind::One, E_UVB, i, 1});
        c.it_idx = 0;
        c.time_idx = 1;
        Bytes log{'I', 1, 1};
        log.insert(log.end(), static_cast<std::size_t>(fillers), 0);
        Result r;
        CHECK(decode_frames(log.data(), 0, log.size(), c, r) == Status::Ok);
        CHECK_EQ(r.rows, fillers == 253 ? 1 : 0);
        CHECK_EQ(r.corrupt, fillers == 253 ? 0 : 1);
    }
}

static void test_overflow_is_reported() {
    Config cfg = simple_config();
    cfg.frames[F_I].predictor[2] = P_MINTHR;
    // a packed encoding, so no 32-bit truncation hides the sum
    cfg.frames[F_I].ops[2] = {OpKind::Tag8_8SVB, -1, 2, 1};
    cfg.minthrottle = std::numeric_limits<int64_t>::max();
    Bytes log;
    put_i(log, 1, 1, 1, 0);  // 1 + INT64_MAX
    Result r;
    CHECK(decode_frames(log.data(), 0, log.size(), cfg, r) == Status::Overflow);
    // a value that stays in range is fine
    Bytes ok;
    put_i(ok, 1, 1, -1, 0);
    CHECK(decode_frames(ok.data(), 0, ok.size(), cfg, r) == Status::Ok);
    CHECK_EQ(r.main[2], std::numeric_limits<int64_t>::max() - 1);
}

static void test_validate_rejects_what_python_handles_differently() {
    Config a = simple_config();
    a.frames[F_I].predictor[2] = P_STRAIGHT;  // no second previous row in an I frame
    CHECK(validate(a) == Status::Unsupported);
    Config b = simple_config();
    b.p_denom = 0;
    CHECK(validate(b) == Status::Unsupported);
    Config c = simple_config();
    c.frames[F_P].ops.push_back({OpKind::One, E_SVB, 4, 1});  // past the last field
    CHECK(validate(c) == Status::Unsupported);
    Config d = simple_config();
    d.frames[F_P].ops[1].encoding = 2;  // not a blackbox encoding
    CHECK(validate(d) == Status::Unsupported);
    CHECK(validate(simple_config()) == Status::Ok);
}

int main() {
    test_varints();
    test_truncated_and_overlong_varints();
    test_sext_and_zigzag();
    test_tag2_3s32();
    test_tag8_4s16();
    test_tag8_8svb();
    test_elias();
    test_i_and_p_frames();
    test_avg2_truncates_toward_zero();
    test_skipped_iterations();
    test_corruption_resyncs();
    test_log_end_and_events();
    test_time_rollover();
    test_frame_length_limit();
    test_overflow_is_reported();
    test_validate_rejects_what_python_handles_differently();
    if (g_failed) {
        std::fprintf(stderr, "%d of %d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("all %d checks passed\n", g_checks);
    return 0;
}
