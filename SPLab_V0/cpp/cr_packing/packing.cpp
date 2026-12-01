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
                int col = std::clamp(x[index[3]] / 1000, 0, 17);
                if (mirrored) col = 17 - col;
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

PyObject* history(PyObject*, PyObject* args) {
    PyObject *ticks_arg, *counts_arg, *fields, *log_arg, *columns_arg, *latest_arg;
    int side;
    if (!PyArg_ParseTuple(args, "OiOOOOO", &ticks_arg, &side, &counts_arg, &fields,
                          &log_arg, &columns_arg, &latest_arg)) return nullptr;
    auto* tick = array(ticks_arg, NPY_INT32, 1);
    auto* counts = array(counts_arg, NPY_INT32, 1);
    auto* log = array(log_arg, NPY_INT16, 4, true);
    auto* columns = array(columns_arg, NPY_INTP, 1);
    auto* latest = array(latest_arg, NPY_INTP, 2, true);
    if (!log || !columns || !latest || PyArray_DIM(log, 1) != 2 ||
        PyArray_DIM(log, 3) != event_fields || side < 0 || side > 1 ||
        !PyTuple_Check(fields) || PyTuple_Size(fields) != event_fields) {
        return invalid("invalid public history buffers");
    }
    const auto batch = PyArray_DIM(log, 0);
    const auto capacity = PyArray_DIM(log, 2);
    if (!shape(tick, {batch}) || !shape(counts, {batch}) || PyArray_DIM(latest, 0) != batch)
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
            if (side == 0) continue;
            const int card = dest[0];
            if (card < 0 || card >= PyArray_DIM(columns, 0)) {
                bad = true;
                break;
            }
            const auto col = at1<npy_intp>(columns, card);
            if (col >= PyArray_DIM(latest, 1)) {
                bad = true;
                break;
            }
            if (col >= 0) {
                auto* last = static_cast<npy_intp*>(PyArray_GETPTR2(latest, b, col));
                *last = std::max(*last, position);
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (bad) return invalid("invalid event count or public card id");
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

PyMethodDef methods[] = {
    {"entities", entities, METH_VARARGS, "Pack sorted public entity tokens and overflow."},
    {"history", history, METH_VARARGS, "Update visible events and cycle constraints."},
    {"public_cycles", public_cycles, METH_VARARGS, "Read the four latest shown enemy cards."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_packing", nullptr, -1, methods};

} // namespace

PyMODINIT_FUNC PyInit__packing() {
    import_array();
    return PyModule_Create(&module);
}
