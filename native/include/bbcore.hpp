// Frame decoder core for Betaflight / INAV blackbox logs.
//
// This is a C++ port of the frame loop in flightdoc/formats/bbdecode.py
// (_Parser.parse). Header parsing and field compilation stay in Python;
// this library takes the compiled field layout and decodes the binary frame
// stream that follows the headers.
//
// The Python decoder is the reference. Every rule here mirrors it, including
// its corruption recovery, and integer results are bit-exact. Python integers
// never overflow, so wherever an int64 could overflow the decoder stops and
// returns Status::Overflow; the caller then reruns the session in Python.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bbcore {

// predictors (same numbers as the blackbox header)
enum Predictor : int {
    P_ZERO = 0, P_PREV = 1, P_STRAIGHT = 2, P_AVG2 = 3, P_MINTHR = 4,
    P_MOTOR0 = 5, P_INC = 6, P_HOME = 7, P_1500 = 8, P_VBATREF = 9,
    P_LASTTIME = 10, P_MINMOTOR = 11,
    P_HOME1 = 256,  // second half of a home coordinate pair
};

// encodings
enum Encoding : int {
    E_SVB = 0, E_UVB = 1, E_NEG14 = 3, E_EDELTA_U = 4, E_EDELTA_S = 5,
    E_TAG8_8SVB = 6, E_TAG2_3S32 = 7, E_TAG8_4S16 = 8, E_NULL = 9,
    E_EGAMMA_U = 10, E_EGAMMA_S = 11,
};

// event ids
enum EventId : int {
    EV_SYNC_BEEP = 0, EV_AUTOTUNE_START = 10, EV_AUTOTUNE_RESULT = 11,
    EV_AUTOTUNE_TARGETS = 12, EV_INFLIGHT_ADJ = 13, EV_LOGGING_RESUME = 14,
    EV_DISARM = 15, EV_GTUNE_RESULT = 20, EV_FLIGHT_MODE = 30, EV_LOG_END = 255,
};

// One step of a frame: either a single field or a group of fields that share
// a packed encoding.
enum class OpKind : uint8_t { Inc = 0, One = 1, Tag8_4S16 = 2, Tag2_3S32 = 3, Tag8_8SVB = 4 };

struct Op {
    OpKind kind;
    int encoding;  // only used by OpKind::One
    int first;     // first field index
    int count;     // number of consecutive fields
};

struct FrameSpec {
    bool present = false;          // frame type has field definitions
    std::vector<int> predictor;    // one per field
    std::vector<uint8_t> is_signed;
    std::vector<Op> ops;
    std::size_t fields() const { return predictor.size(); }
};

enum FrameIndex { F_I = 0, F_P = 1, F_G = 2, F_H = 3, F_S = 4, F_COUNT = 5 };

struct Config {
    FrameSpec frames[F_COUNT];
    bool tag8_4s16_v1 = false;    // Data version < 2 uses the older TAG8_4S16 layout
    int64_t i_interval = 32, p_num = 1, p_denom = 1;
    int64_t minthrottle = 1150, motor_low = 1150, vbatref = 4095;
    int it_idx = -1, time_idx = -1, motor0 = -1;
    int home_idx0 = -1, home_idx1 = -1, g_time_idx = -1;
};

// An event frame. Which of v[] are meaningful depends on id; see the
// Python side (bbdecode._event_data) for the mapping to dict keys.
struct Event {
    int64_t time;   // time the Python decoder records the event at
    int32_t id;
    int32_t flag;   // EV_INFLIGHT_ADJ: 1 when v[1] holds float32 bits
    int64_t v[5];
};

struct Result {
    std::vector<int64_t> main;   // row-major, rows * fields
    std::size_t rows = 0;
    std::vector<int64_t> slow_time, slow;   // slow: rows * S fields
    std::vector<int64_t> gps_time, gps;     // gps: rows * G fields
    std::vector<Event> events;
    int64_t corrupt = 0;
    bool clean_end = false;
};

enum class Status : int {
    Ok = 0,
    Unsupported = 1,  // a layout the Python decoder handles differently (or rejects)
    Overflow = 2,     // a value left the int64 range
};

// Check that cfg is something this decoder reproduces exactly.
Status validate(const Config& cfg);

// Decode frames from data[pos, end). `pos` is where the Python header reader
// stopped (the first frame marker). On anything but Status::Ok the contents
// of `out` are unspecified.
Status decode_frames(const uint8_t* data, std::size_t pos, std::size_t end,
                     const Config& cfg, Result& out);

// Variable-length readers, exposed for unit tests. They follow the Python
// _Stream methods exactly, including how they report a truncated stream.
class Stream {
public:
    Stream(const uint8_t* d, std::size_t pos, std::size_t end) : d_(d), pos_(pos), end_(end) {}

    uint32_t byte();
    uint32_t uvb();
    int64_t svb();
    uint32_t bit();
    uint64_t bits(int n);
    void align() { bitcount_ = 0; }
    uint64_t elias_delta_u32();
    uint64_t elias_gamma_u32();

    void tag2_3s32(int64_t out[3]);
    void tag8_4s16_v1(int64_t out[4]);
    void tag8_4s16_v2(int64_t out[4]);
    void tag8_8svb(int count, int64_t out[8]);

    std::size_t pos() const { return pos_; }
    void set_pos(std::size_t p) { pos_ = p; }
    bool eof() const { return eof_; }
    void clear_eof() { eof_ = false; }

private:
    const uint8_t* d_;
    std::size_t pos_;
    std::size_t end_;
    bool eof_ = false;
    uint32_t bitbuf_ = 0;
    int bitcount_ = 0;
};

inline int64_t zigzag(uint64_t v) {
    return static_cast<int64_t>(v >> 1) ^ -static_cast<int64_t>(v & 1);
}

inline int64_t sext(uint64_t v, int bits) {
    const uint64_t sign = uint64_t(1) << (bits - 1);
    return static_cast<int64_t>(v & (sign - 1)) - static_cast<int64_t>(v & sign);
}

}  // namespace bbcore
