// CPython binding for the blackbox frame decoder (flightdoc.formats._bbcore).
//
// Thin layer: converts the field layout that bbdecode.py compiles into a
// bbcore::Config, runs bbcore::decode_frames without the GIL and hands the
// flat results back as bytes for numpy. Returns None when the core declines
// a session, which tells bbdecode.py to decode it in Python instead.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <climits>
#include <new>
#include <vector>

#include "bbcore.hpp"

namespace {

bool as_int64(PyObject* o, int64_t& out) {
    long long v = PyLong_AsLongLong(o);
    if (v == -1 && PyErr_Occurred()) return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool as_int(PyObject* o, int& out) {
    int64_t v;
    if (!as_int64(o, v)) return false;
    if (v < INT_MIN || v > INT_MAX) {
        PyErr_SetString(PyExc_OverflowError, "value does not fit in an int");
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool int_list(PyObject* seq, std::vector<int>& out) {
    PyObject* fast = PySequence_Fast(seq, "expected a sequence of ints");
    if (!fast) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    out.resize(static_cast<std::size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(fast);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!as_int(items[i], out[static_cast<std::size_t>(i)])) {
            Py_DECREF(fast);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

// frame: None or (predictor, signed, ops); ops: [(kind, encoding, first, count), ...]
bool frame_spec(PyObject* frame, bbcore::FrameSpec& spec) {
    if (frame == Py_None) {
        spec.present = false;
        return true;
    }
    PyObject *pred, *sign, *ops;
    if (!PyArg_ParseTuple(frame, "OOO", &pred, &sign, &ops)) return false;
    std::vector<int> signs;
    if (!int_list(pred, spec.predictor) || !int_list(sign, signs)) return false;
    spec.is_signed.resize(signs.size());
    for (std::size_t i = 0; i < signs.size(); ++i) spec.is_signed[i] = signs[i] != 0;
    PyObject* fast = PySequence_Fast(ops, "ops must be a sequence");
    if (!fast) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    spec.ops.clear();
    spec.ops.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        int kind, enc, first, count;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(fast, i), "iiii", &kind, &enc, &first, &count)) {
            Py_DECREF(fast);
            return false;
        }
        if (kind < 0 || kind > static_cast<int>(bbcore::OpKind::Tag8_8SVB)) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, "unknown op kind");
            return false;
        }
        spec.ops.push_back({static_cast<bbcore::OpKind>(kind), enc, first, count});
    }
    Py_DECREF(fast);
    spec.present = !spec.predictor.empty();
    return true;
}

bool parse_config(PyObject* t, bbcore::Config& cfg) {
    PyObject *v1, *i_int, *p_num, *p_den, *minthr, *motor_low, *vbatref, *frames;
    int it_idx, time_idx, motor0, home0, home1, g_time;
    if (!PyArg_ParseTuple(t, "OOOOOOOiiiiiiO", &v1, &i_int, &p_num, &p_den, &minthr, &motor_low,
                          &vbatref, &it_idx, &time_idx, &motor0, &home0, &home1, &g_time, &frames))
        return false;
    const int truth = PyObject_IsTrue(v1);
    if (truth < 0) return false;
    cfg.tag8_4s16_v1 = truth != 0;
    if (!as_int64(i_int, cfg.i_interval) || !as_int64(p_num, cfg.p_num) ||
        !as_int64(p_den, cfg.p_denom) || !as_int64(minthr, cfg.minthrottle) ||
        !as_int64(motor_low, cfg.motor_low) || !as_int64(vbatref, cfg.vbatref))
        return false;
    cfg.it_idx = it_idx;
    cfg.time_idx = time_idx;
    cfg.motor0 = motor0;
    cfg.home_idx0 = home0;
    cfg.home_idx1 = home1;
    cfg.g_time_idx = g_time;
    PyObject* fast = PySequence_Fast(frames, "frames must be a sequence");
    if (!fast) return false;
    if (PySequence_Fast_GET_SIZE(fast) != bbcore::F_COUNT) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "frames must hold I, P, G, H and S");
        return false;
    }
    for (int f = 0; f < bbcore::F_COUNT; ++f) {
        if (!frame_spec(PySequence_Fast_GET_ITEM(fast, f), cfg.frames[f])) {
            Py_DECREF(fast);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

PyObject* int64_bytes(const std::vector<int64_t>& v) {
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(v.data()),
                                     static_cast<Py_ssize_t>(v.size() * sizeof(int64_t)));
}

struct BufferGuard {
    Py_buffer view{};
    bool held = false;
    ~BufferGuard() {
        if (held) PyBuffer_Release(&view);
    }
};

PyObject* build_result(bbcore::Result& res) {
    // main goes out as a bytearray so numpy gets a writable view, like the
    // Python decoder's own array
    PyObject* main = PyByteArray_FromStringAndSize(
        reinterpret_cast<const char*>(res.main.data()),
        static_cast<Py_ssize_t>(res.main.size() * sizeof(int64_t)));
    if (!main) return nullptr;
    std::vector<int64_t>().swap(res.main);

    PyObject* events = PyList_New(static_cast<Py_ssize_t>(res.events.size()));
    if (!events) {
        Py_DECREF(main);
        return nullptr;
    }
    for (std::size_t i = 0; i < res.events.size(); ++i) {
        const bbcore::Event& e = res.events[i];
        PyObject* item = Py_BuildValue("(LiiLLLLL)", static_cast<long long>(e.time), e.id, e.flag,
                                       static_cast<long long>(e.v[0]), static_cast<long long>(e.v[1]),
                                       static_cast<long long>(e.v[2]), static_cast<long long>(e.v[3]),
                                       static_cast<long long>(e.v[4]));
        if (!item) {
            Py_DECREF(main);
            Py_DECREF(events);
            return nullptr;
        }
        PyList_SET_ITEM(events, static_cast<Py_ssize_t>(i), item);
    }
    return Py_BuildValue("(NnNNNNNLO)", main, static_cast<Py_ssize_t>(res.rows),
                         int64_bytes(res.slow_time), int64_bytes(res.slow),
                         int64_bytes(res.gps_time), int64_bytes(res.gps), events,
                         static_cast<long long>(res.corrupt), res.clean_end ? Py_True : Py_False);
}

PyObject* decode_frames(PyObject*, PyObject* args) {
    BufferGuard buf;
    Py_ssize_t pos, end;
    PyObject* cfg_obj;
    if (!PyArg_ParseTuple(args, "y*nnO", &buf.view, &pos, &end, &cfg_obj)) return nullptr;
    buf.held = true;
    if (pos < 0 || end < pos || end > buf.view.len) {
        PyErr_SetString(PyExc_ValueError, "byte range outside the buffer");
        return nullptr;
    }
    try {
        bbcore::Config cfg;
        if (!parse_config(cfg_obj, cfg)) return nullptr;
        bbcore::Result res;
        bbcore::Status st = bbcore::Status::Ok;
        bool oom = false;
        Py_BEGIN_ALLOW_THREADS
        try {
            st = bbcore::decode_frames(static_cast<const uint8_t*>(buf.view.buf),
                                       static_cast<std::size_t>(pos), static_cast<std::size_t>(end),
                                       cfg, res);
        } catch (const std::bad_alloc&) {
            oom = true;
        }
        Py_END_ALLOW_THREADS
        if (oom) return PyErr_NoMemory();
        if (st != bbcore::Status::Ok) Py_RETURN_NONE;
        return build_result(res);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyMethodDef methods[] = {
    {"decode_frames", decode_frames, METH_VARARGS,
     "decode_frames(data, pos, end, config) -> tuple or None\n\n"
     "Decode blackbox frames from data[pos:end]. Returns None when the session\n"
     "needs the Python decoder."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_bbcore", "Native blackbox frame decoder.", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__bbcore(void) { return PyModule_Create(&module); }
