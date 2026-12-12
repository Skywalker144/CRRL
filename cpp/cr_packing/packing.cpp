// CPU packing of the pinned crforge observations. NumPy owns all output buffers.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <array>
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

// V5_ENTITY followed by V5_TIMERS, in arena.py order. Keep each seat's
// normalized rows in scratch space only until its tokens have been written.
enum V5Field { row_id, kind, side, x, y, dx, dy, max_hp = 8, flags, deploy_ms,
               target_x, target_y, attack_ms = 14, aim_x = 16, aim_y,
               timer_begin = 25, field_count = timer_begin + 7 };
struct V5Row {
    int priority;
    int32_t cost;
    std::array<int32_t, field_count> data;
    bool target;

    bool operator<(const V5Row& other) const {
        if (priority != other.priority) return priority < other.priority;
        if (cost != other.cost) return cost > other.cost;
        const auto hp = std::max(0, data[max_hp]), rhs = std::max(0, other.data[max_hp]);
        if (hp != rhs) return hp > rhs;
        const auto diff = std::mismatch(data.begin(), data.end(), other.data.begin());
        if (diff.first != data.end()) return *diff.first < *diff.second;
        return target < other.target;
    }
};

// Match NumPy int32 arithmetic before clipping, including INT32_MIN.
int32_t reflect(int32_t extent, int32_t value) {
    int64_t result = int64_t(extent) - value;
    if (result > INT32_MAX) result -= int64_t{1} << 32;
    return static_cast<int32_t>(result);
}

PyObject* pack_v5(PyObject*, PyObject* args) {
    PyObject *fields, *counts_arg, *target_arg, *flip_arg, *cost_arg;
    PyObject *tokens_arg, *timers_arg, *grid_arg, *ids_arg;
    int tower, character, building, area, projectile, building_flag, privileged;
    if (!PyArg_ParseTuple(args, "OOOOO(iiiiii)pOOOO", &fields, &counts_arg, &target_arg, &flip_arg,
                          &cost_arg, &tower, &character, &building, &area, &projectile, &building_flag,
                          &privileged, &tokens_arg, &timers_arg, &grid_arg, &ids_arg)) return nullptr;
    auto* target = array(target_arg, privileged ? NPY_INT32 : NPY_BOOL, 2);
    auto* counts = array(counts_arg, NPY_INT32, privileged ? 2 : 1);
    auto* flips = array(flip_arg, NPY_BOOL, 1);
    auto* costs = array(cost_arg, NPY_INT32, 1);
    auto* tokens = array(tokens_arg, NPY_INT16, 3, true);
    auto* timers = array(timers_arg, NPY_INT32, 3, true);
    auto* grid = array(grid_arg, NPY_UINT8, 4, true);
    auto* ids = array(ids_arg, NPY_INT16, 2, true);
    if (!target || !costs || !PyTuple_Check(fields) || PyTuple_GET_SIZE(fields) != field_count)
        return invalid("invalid V5 entity fields");
    const auto batch = PyArray_DIM(target, 0), capacity = PyArray_DIM(target, 1);
    if (batch > NPY_MAX_INTP / 2 || capacity > INT16_MAX)
        return invalid("V5 entity table too large");
    const auto seats = privileged ? 2 * batch : batch;
    if (!(privileged ? shape(counts, {batch, capacity}) : shape(counts, {batch})) ||
        !shape(flips, {seats}) || !shape(tokens, {seats, token_capacity, timer_begin + 1}) ||
        !shape(timers, {seats, token_capacity, field_count - timer_begin}) ||
        !shape(grid, {seats, 2, 32, 18}) ||
        (ids_arg != Py_None && (privileged || !shape(ids, {seats, token_capacity}))))
        return invalid("invalid V5 entity packing layout");
    Array* src[field_count] = {};
    for (int k = 0; k < field_count; ++k) {
        if (privileged && (k == dx || k == dy)) continue;
        src[k] = array(PyTuple_GET_ITEM(fields, k), NPY_INT32, 2);
        if (!shape(src[k], {batch, capacity})) return invalid("invalid V5 entity column");
    }
    std::vector<V5Row> rows;
    std::vector<int> order;
    try {
        rows.resize(capacity);
        order.resize(capacity);
    } catch (...) {
        return PyErr_NoMemory();
    }

    const char* error = nullptr;
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b = 0; b < seats && !error; ++b) {
        const auto g = privileged ? b / 2 : b;
        const auto limit = privileged ? capacity : at1<int32_t>(counts, b);
        if (limit < 0 || limit > capacity) {
            error = "invalid V5 entity count";
            break;
        }
        int n = 0;
        for (int i = 0; i < limit; ++i) {
            if (privileged && !at2<int32_t>(counts, g, i)) continue;
            auto& r = rows[n++];
            auto& d = r.data;
            for (int k = 0; k < field_count; ++k)
                d[k] = src[k] ? at2<int32_t>(src[k], g, i) : 0;
            r.target = privileged ? at2<int32_t>(target, g, i) >= 0 : at2<npy_bool>(target, g, i);
            if (privileged) {
                // True coordinates are physical. Convert to viewer space before
                // sorting. Horizontal data augmentation comes after sorting.
                const int viewer = b % 2;
                if (d[side] < 2) d[side] ^= viewer;
                const int extent = viewer ? 32000 : 18000;
                for (int k : {x, target_x, aim_x}) {
                    auto& v = d[k + viewer];
                    if (k == target_x ? r.target : v >= 0) v = reflect(extent, v);
                }
            }
            if (!r.target) d[target_x] = d[target_y] = 0;
            if (d[kind] != projectile || d[aim_x] == -1) d[aim_x] = d[aim_y] = -1;
            const auto id = int64_t(d[row_id]) + 1;
            if (id < 0 || id > INT32_MAX || id >= PyArray_DIM(costs, 0)) {
                error = "invalid V5 entity vocabulary ID";
                break;
            }
            r.cost = at1<int32_t>(costs, id);
            const bool troop = d[kind] == character;
            const bool structure = d[kind] == building || (troop && (d[flags] & building_flag));
            if (d[kind] == tower) r.priority = 0;
            else if (structure || (troop && (r.cost >= 3000 || d[max_hp] >= 700))) r.priority = 1;
            else if (troop || d[kind] == area) r.priority = 2;
            else r.priority = d[kind] == projectile ? 3 : 4;
        }
        if (error) break;
        std::iota(order.begin(), order.begin() + n, 0);
        std::sort(order.begin(), order.begin() + n, [&](int i, int j) {
            return rows[i] < rows[j] || (i < j && !(rows[j] < rows[i]));
        });
        // Mark both ends of equal adjacent keys, including the 48/49 boundary.
        // The final source-row tie breaker is never evidence of identity.
        if (ids) {
            auto* out = static_cast<int16_t*>(PyArray_GETPTR2(ids, b, 0));
            for (int i = 0; i < std::min(n, token_capacity); ++i) {
                out[i] = static_cast<int16_t>(order[i]);
                if (i && i < 49 && !(rows[order[i - 1]] < rows[order[i]]))
                    out[i - 1] = out[i] = -1;
            }
        }
        const bool flip = at1<npy_bool>(flips, b);
        for (int i = 0; i < n; ++i) {
            auto& r = rows[order[i]];
            auto& d = r.data;
            if (flip) d[x] = reflect(18000, d[x]);
            if (i >= token_capacity) {
                const int owner = std::clamp(d[side], 0, 1);
                const int col = std::clamp(d[x] / 1000, 0, 17), line = std::clamp(d[y] / 1000, 0, 31);
                ++*static_cast<uint8_t*>(PyArray_GETPTR4(grid, b, owner, line, col));
                continue;
            }
            if (flip) {
                d[dx] = reflect(0, d[dx]);
                if (r.target) d[target_x] = reflect(18000, d[target_x]);
                if (d[aim_x] != -1) d[aim_x] = reflect(18000, d[aim_x]);
            }
            auto* token = static_cast<int16_t*>(PyArray_GETPTR3(tokens, b, i, 0));
            auto* time = static_cast<int32_t*>(PyArray_GETPTR3(timers, b, i, 0));
            std::copy(d.begin() + timer_begin, d.end(), time);
            ++d[row_id];
            d[deploy_ms] = d[attack_ms] = 0;
            d[flags] &= 0xffff;
            if (d[flags] > 32767) d[flags] -= 65536;
            for (int k = 0; k < timer_begin; ++k)
                token[k] = static_cast<int16_t>(std::clamp(d[k], -32768, 32767));
            token[timer_begin] = 1;
        }
    }
    Py_END_ALLOW_THREADS
    if (error) return invalid(error);
    Py_RETURN_NONE;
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
    {"pack_v5", pack_v5, METH_VARARGS, "Pack V5 public or privileged entity columns."},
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
