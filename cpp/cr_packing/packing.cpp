// CPU packing of the pinned crforge public observation. NumPy owns all buffers.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <vector>

namespace {

using Array = PyArrayObject;
constexpr int entity_fields = 19;
constexpr int token_capacity = 96;
constexpr int event_fields = 7;
constexpr int recent_events = 8;

Array* array(PyObject* obj, int dtype, int ndim, bool output = false) {
    if (!PyArray_Check(obj)) return nullptr;
    auto* a = reinterpret_cast<Array*>(obj);
    if (PyArray_TYPE(a) != dtype || PyArray_NDIM(a) != ndim ||
        !PyArray_ISNOTSWAPPED(a) || !PyArray_ISALIGNED(a) ||
        (output && !PyArray_ISCARRAY(a))) return nullptr;
    return a;
}

PyObject* invalid(const char* message) {
    PyErr_SetString(PyExc_ValueError, message);
    return nullptr;
}

template<typename T> T at1(Array* a, npy_intp i) {
    return *static_cast<T*>(PyArray_GETPTR1(a, i));
}

template<typename T> T at2(Array* a, npy_intp i, npy_intp j) {
    return *static_cast<T*>(PyArray_GETPTR2(a, i, j));
}

bool shape(Array* a, std::initializer_list<npy_intp> dims) {
    return a && std::equal(dims.begin(), dims.end(), PyArray_DIMS(a));
}

PyObject* entities(PyObject*, PyObject* args) {
    PyObject *raw_arg, *counts_arg, *flip_arg, *fields_arg, *tokens_arg, *grid_arg;
    int target;
    if (!PyArg_ParseTuple(args, "OOOOiOO", &raw_arg, &counts_arg, &flip_arg, &fields_arg,
                          &target, &tokens_arg, &grid_arg)) return nullptr;
    auto* raw = array(raw_arg, NPY_INT32, 3);
    auto* counts = array(counts_arg, NPY_INT32, 1);
    auto* flip = array(flip_arg, NPY_BOOL, 1);
    auto* fields = array(fields_arg, NPY_INTP, 1);
    auto* tokens = array(tokens_arg, NPY_INT16, 3, true);
    auto* overflow = array(grid_arg, NPY_UINT8, 4, true);
    if (!raw) return invalid("expected strided int32 entity rows");
    const auto batch = PyArray_DIM(raw, 0);
    const auto capacity = PyArray_DIM(raw, 1);
    const auto width = PyArray_DIM(raw, 2);
    if (!shape(counts, {batch}) || !shape(flip, {batch}) || !shape(fields, {entity_fields}) ||
        !shape(tokens, {batch, token_capacity, entity_fields}) || !shape(overflow, {batch, 2, 32, 18}) ||
        target < 0 || target >= width || PyArray_STRIDE(raw, 2) != sizeof(int32_t)) {
        return invalid("invalid entity packing layout");
    }
    npy_intp index[entity_fields];
    for (int k = 0; k < entity_fields; ++k) {
        index[k] = at1<npy_intp>(fields, k);
        if (index[k] < 0 || index[k] >= width) return invalid("invalid public field index");
    }
    for (npy_intp b = 0; b < batch; ++b) {
        const auto count = at1<int32_t>(counts, b);
        if (count < 0 || count > capacity) return invalid("invalid entity count");
    }

    // Use public fields in ENTITY order as the sort key, including original row
    // index as the last tie breaker to match NumPy's stable lexsort.
    std::vector<int> order;
    try {
        order.resize(capacity);
    } catch (...) {
        return PyErr_NoMemory();
    }
    long dropped = 0;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < batch; ++b) {
        const auto n = at1<int32_t>(counts, b);
        const bool mirrored = at1<npy_bool>(flip, b);
        auto row = [&](int i) {
            return static_cast<const int32_t*>(PyArray_GETPTR3(raw, b, i, 0));
        };
        std::iota(order.begin(), order.begin() + n, 0);
        std::sort(order.begin(), order.begin() + n, [&](int i, int j) {
            const auto* x = row(i);
            const auto* y = row(j);
            for (auto k : index) {
                if (x[k] != y[k]) return x[k] < y[k];
            }
            return i < j;
        });

        for (int i = 0; i < n; ++i) {
            const auto* x = row(order[i]);
            if (i >= token_capacity) {
                const int64_t world_x = x[index[3]];
                const auto col = std::clamp<int64_t>((mirrored ? 18000 - world_x : world_x) / 1000, 0, 17);
                const auto side = std::clamp(x[index[2]], 0, 1);
                const auto lane_row = std::clamp(x[index[4]] / 1000, 0, 31);
                ++*static_cast<uint8_t*>(PyArray_GETPTR4(overflow, b, side, lane_row, col));
                ++dropped;
                continue;
            }
            auto* dest = static_cast<int16_t*>(PyArray_GETPTR3(tokens, b, i, 0));
            for (int k = 0; k < entity_fields; ++k) {
                int64_t value = x[index[k]];
                if (k == 0) ++value; // Reserve token ID zero for padding.
                if (mirrored) {
                    if (k == 5) value = -value; // dx
                    const bool target_x = k == 11 && x[target] >= 0;
                    const bool aim_x = k == 16 && x[index[1]] == 3 && value != -1;
                    if (k == 3 || target_x || aim_x) value = 18000 - value;
                }
                // Flags use the entire word, including bit 15 of the signed storage.
                if (k == 9) {
                    value &= 0xffff;
                    if (value > 32767) value -= 65536;
                }
                dest[k] = static_cast<int16_t>(std::clamp<int64_t>(value, -32768, 32767));
            }
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(dropped);
}

// The Python packer supplies the same priority keys to both this sorter and
// NumPy. Break equal keys by source row to match stable lexsort.
PyObject* entity_order(PyObject*, PyObject* args) {
    PyObject *keys_arg, *counts_arg;
    if (!PyArg_ParseTuple(args, "OO", &keys_arg, &counts_arg)) return nullptr;
    auto* keys = array(keys_arg, NPY_INT32, 3);
    auto* counts = array(counts_arg, NPY_INT32, 1);
    if (!keys || PyArray_STRIDE(keys, 2) != sizeof(int32_t))
        return invalid("expected contiguous int32 public entity keys");
    const auto batch = PyArray_DIM(keys, 0), capacity = PyArray_DIM(keys, 1), width = PyArray_DIM(keys, 2);
    if (capacity < 1 || width < 1 || !shape(counts, {batch}))
        return invalid("invalid public entity ordering layout");
    for (npy_intp b = 0; b < batch; ++b) {
        const auto n = at1<int32_t>(counts, b);
        if (n < 0 || n > capacity) return invalid("invalid public entity count");
    }
    npy_intp dims[] = {batch, capacity};
    auto* out = reinterpret_cast<Array*>(PyArray_SimpleNew(2, dims, NPY_INT32));
    if (!out) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < batch; ++b) {
        auto* order = static_cast<int32_t*>(PyArray_GETPTR2(out, b, 0));
        std::iota(order, order + capacity, 0);
        std::sort(order, order + at1<int32_t>(counts, b), [&](int i, int j) {
            const auto* x = static_cast<const int32_t*>(PyArray_GETPTR3(keys, b, i, 0));
            const auto* y = static_cast<const int32_t*>(PyArray_GETPTR3(keys, b, j, 0));
            for (npy_intp k = 0; k < width; ++k)
                if (x[k] != y[k]) return x[k] < y[k];
            return i < j;
        });
    }
    Py_END_ALLOW_THREADS
    return reinterpret_cast<PyObject*>(out);
}

PyObject* history(PyObject*, PyObject* args) {
    PyObject *ticks_arg, *counts_arg, *fields, *log_arg;
    int side, shown;
    if (!PyArg_ParseTuple(args, "OiiOOO", &ticks_arg, &side, &shown, &counts_arg, &fields, &log_arg)) return nullptr;
    auto* tick = array(ticks_arg, NPY_INT32, 1);
    auto* counts = array(counts_arg, NPY_INT32, 1);
    auto* log = array(log_arg, NPY_INT16, 4, true);
    if (!log || PyArray_DIM(log, 1) != 2 ||
        PyArray_DIM(log, 3) != event_fields || side < 0 || side > 1 ||
        !PyTuple_Check(fields) || PyTuple_Size(fields) != event_fields) {
        return invalid("invalid public history buffers");
    }
    const auto batch = PyArray_DIM(log, 0);
    const auto capacity = PyArray_DIM(log, 2);
    if (!shape(tick, {batch}) || !shape(counts, {batch}))
        return invalid("invalid public history counts");

    Array* source[event_fields];
    for (int k = 0; k < event_fields; ++k) {
        source[k] = array(PyTuple_GET_ITEM(fields, k), NPY_INT32, 2);
        if (!source[k] || PyArray_DIM(source[k], 0) != batch ||
            PyArray_DIM(source[k], 1) < recent_events) return invalid("invalid public history source");
    }

    // EVENT fields are card, ticks, x, y, flags, point_ticks, kind.
    bool bad = false;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < batch && !bad; ++b) {
        const auto count = at1<int32_t>(counts, b);
        const auto now = at1<int32_t>(tick, b);
        if (count < 0 || count > capacity) {
            bad = true;
            break;
        }
        for (int j = 0; j < std::min(count, recent_events); ++j) {
            const auto position = static_cast<npy_intp>(count - 1 - j);
            auto* dest = static_cast<int16_t*>(PyArray_GETPTR4(log, b, side, position, 0));
            for (int k = 0; k < event_fields; ++k) {
                int64_t value = at2<int32_t>(source[k], b, j);
                if (k == 0) ++value;
                if (k == 1) value = now - value;
                if (k == 5) value = value >= 0 ? now - value : -1;
                dest[k] = static_cast<int16_t>(value);
            }
            if (side == 1 && !(dest[4] & shown)) dest[0] = 0;
        }
    }
    Py_END_ALLOW_THREADS
    if (bad) return invalid("invalid event count");
    Py_RETURN_NONE;
}

PyObject* public_cycles(PyObject*, PyObject* args) {
    PyObject *events_arg, *count_arg, *queue_arg;
    int shown;
    if (!PyArg_ParseTuple(args, "OOiO", &events_arg, &count_arg, &shown, &queue_arg))
        return nullptr;
    auto* events = array(events_arg, NPY_INT16, 4);
    auto* count = array(count_arg, NPY_INT32, 2);
    auto* enemy = array(queue_arg, NPY_INT16, 2, true);
    if (!events || PyArray_DIM(events, 1) != 2 || PyArray_DIM(events, 3) != event_fields)
        return invalid("invalid public cycle events");
    const auto batch = PyArray_DIM(events, 0);
    const auto capacity = PyArray_DIM(events, 2);
    if (!shape(count, {batch, 2}) || !shape(enemy, {batch, 4}))
        return invalid("invalid public cycle buffers");

    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < batch; ++b) {
        const auto n = std::min<npy_intp>(capacity, at2<int32_t>(count, b, 1));
        auto* queue = static_cast<int16_t*>(PyArray_GETPTR2(enemy, b, 0));
        std::fill_n(queue, 4, 0);
        int next = 3;
        for (npy_intp i = n; i > 0 && next >= 0; --i) {
            const auto card = *static_cast<const int16_t*>(PyArray_GETPTR4(events, b, 1, i - 1, 0));
            const auto flags = *static_cast<const int16_t*>(PyArray_GETPTR4(events, b, 1, i - 1, 4));
            if (card > 0 && (flags & shown)) queue[next--] = card;
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// The simulator stores a row of 18 bytes for each board row. Pack four rows
// into nine bytes before starting a new group, including the wrapped boundary
// column of mirrored even-footprint buildings.
PyObject* masks(PyObject*, PyObject* args) {
    PyObject *raw_arg, *flip_arg, *snap_arg;
    if (!PyArg_ParseTuple(args, "OOO", &raw_arg, &flip_arg, &snap_arg)) return nullptr;
    auto* raw = array(raw_arg, NPY_UINT8, 4);
    auto* flip = array(flip_arg, NPY_BOOL, 1);
    auto* snap = array(snap_arg, NPY_BOOL, 2);
    if (!raw) return invalid("expected uint8 mask rows");
    const auto batch = PyArray_DIM(raw, 0);
    if (!shape(raw, {batch, 4, 32, 18}) || PyArray_STRIDE(raw, 3) != 1 ||
        !shape(flip, {batch}) || !shape(snap, {batch, 4})) return invalid("invalid mask layout");
    npy_intp dims[] = {batch, 4, 72};
    auto* packed = reinterpret_cast<Array*>(PyArray_SimpleNew(3, dims, NPY_UINT8));
    auto* playable = reinterpret_cast<Array*>(PyArray_SimpleNew(2, dims, NPY_BOOL));
    if (!packed || !playable) {
        Py_XDECREF(packed);
        Py_XDECREF(playable);
        return nullptr;
    }
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < batch; ++b) {
        for (int slot = 0; slot < 4; ++slot) {
            auto* out = static_cast<uint8_t*>(PyArray_GETPTR3(packed, b, slot, 0));
            const int shift = at2<npy_bool>(snap, b, slot) ? (b % 2 ? 1 : -1) : 0;
            uint32_t bits = 0;
            uint8_t any = 0;
            for (int y = 0; y < 32; ++y) {
                const auto* row = static_cast<uint8_t*>(PyArray_GETPTR4(raw, b, slot, y, 0));
                uint32_t line = 0;
                for (int x = 0; x < 18; ++x) {
                    any |= row[x];
                    line |= uint32_t(row[x] & 1) << (at1<npy_bool>(flip, b) ? 17 - x : x);
                }
                if (at1<npy_bool>(flip, b)) {
                    if (shift == 1) line = ((line << 1) & 0x3ffff) | (line >> 17);
                    if (shift == -1) line = (line >> 1) | ((line & 1) << 17);
                }
                const int offset = (2 * y) % 8;
                bits |= line << offset;
                *out++ = static_cast<uint8_t>(bits);
                *out++ = static_cast<uint8_t>(bits >> 8);
                bits >>= 16;
                if (offset == 6) {
                    *out++ = static_cast<uint8_t>(bits);
                    bits = 0;
                }
            }
            *static_cast<npy_bool*>(PyArray_GETPTR2(playable, b, slot)) = any != 0;
        }
    }
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NN", packed, playable);
}

PyObject* unit_targets(PyObject*, PyObject* args) {
    PyObject *fields, *flip_arg, *cost_arg, *roles_arg;
    int character, building, alive;
    if (!PyArg_ParseTuple(args, "OOOOiii", &fields, &flip_arg, &cost_arg, &roles_arg,
                          &character, &building, &alive)) return nullptr;
    if (!PyTuple_Check(fields) || PyTuple_GET_SIZE(fields) != 9) return invalid("expected nine unit fields");
    Array* src[9];
    for (int i = 0; i < 9; ++i) {
        src[i] = array(PyTuple_GET_ITEM(fields, i), NPY_INT32, 2);
        if (!src[i]) return invalid("expected strided int32 unit fields");
    }
    const auto games = PyArray_DIM(src[0], 0), capacity = PyArray_DIM(src[0], 1);
    if (games > NPY_MAX_INTP / 2) return invalid("unit batch is too large");
    for (auto* field : src)
        if (!shape(field, {games, capacity})) return invalid("inconsistent unit field layout");
    auto* flips = array(flip_arg, NPY_BOOL, 1);
    auto* cost = array(cost_arg, NPY_FLOAT32, 1);
    auto* roles = array(roles_arg, NPY_INT8, 1);
    if (!shape(flips, {2 * games}) || !cost || !shape(roles, {PyArray_DIM(cost, 0)}))
        return invalid("invalid unit lookup layout");
    npy_intp dims[] = {2 * games, 6, 72};
    auto* power = reinterpret_cast<Array*>(PyArray_SimpleNew(1, dims, NPY_FLOAT32));
    auto* heat = reinterpret_cast<Array*>(PyArray_ZEROS(3, dims, NPY_UINT8, 0));
    if (!power || !heat) {
        Py_XDECREF(power);
        Py_XDECREF(heat);
        return nullptr;
    }
    bool bad = false;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp g = 0; g < games && !bad; ++g) {
        enum Field { present, unit_kind, side, flags, row_id, hp, max_hp, x, y };
        // bincount accumulates in double in row order before casting to float32.
        double sum[2] = {};
        for (npy_intp e = 0; e < capacity; ++e) {
            auto read = [&](int k) { return at2<int32_t>(src[k], g, e); };
            if (!read(present)) continue;
            const int kind = read(unit_kind), owner = read(side), id = read(row_id);
            if ((kind != character && kind != building) || owner < 0 || owner > 1 ||
                !(read(flags) & alive) || id < 0) continue;
            if (id >= PyArray_DIM(cost, 0) || at1<int8_t>(roles, id) > 2) {
                bad = true;
                break;
            }
            const double fraction = static_cast<double>(read(hp)) / std::max(1, read(max_hp));
            sum[owner] += std::clamp(fraction, 0., 1.) * at1<float>(cost, id);
            const int role = at1<int8_t>(roles, id);
            if (role < 0) continue;
            for (int viewer = 0; viewer < 2; ++viewer) {
                const auto seat = 2 * g + viewer;
                const bool mirror = (viewer == 0) != bool(at1<npy_bool>(flips, seat));
                const int32_t sx = mirror ? static_cast<int32_t>(18000u - read(x)) : read(x);
                const int32_t sy = viewer ? static_cast<int32_t>(32000u - read(y)) : read(y);
                const auto col = std::clamp(sx / 1000, 0, 17);
                const auto row = std::clamp(sy / 1000, 0, 31);
                const int cell = 18 * row + col;
                *static_cast<uint8_t*>(PyArray_GETPTR3(heat, seat, 3 * (viewer != owner) + role, cell / 8))
                    |= 1 << (cell % 8);
            }
        }
        for (int side = 0; side < 2; ++side)
            *static_cast<float*>(PyArray_GETPTR1(power, 2 * g + side)) = static_cast<float>(sum[side]);
    }
    Py_END_ALLOW_THREADS
    if (bad) {
        Py_DECREF(power);
        Py_DECREF(heat);
        return invalid("invalid live unit vocabulary ID or role");
    }
    return Py_BuildValue("NN", power, heat);
}

PyMethodDef methods[] = {
    {"masks", masks, METH_VARARGS, "Mirror and pack public placement masks."},
    {"unit_targets", unit_targets, METH_VARARGS, "Aggregate privileged unit strength and spatial labels."},
    {"entities", entities, METH_VARARGS, "Pack sorted public entity tokens and overflow."},
    {"entity_order", entity_order, METH_VARARGS, "Sort V5 public entity keys."},
    {"history", history, METH_VARARGS, "Update visible events."},
    {"public_cycles", public_cycles, METH_VARARGS, "Read the four latest shown enemy cards."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_packing", nullptr, -1, methods};

} // namespace

PyMODINIT_FUNC PyInit__packing() {
    import_array();
    return PyModule_Create(&module);
}
