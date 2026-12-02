#include "observation.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace py = pybind11;
using namespace lane;
namespace {
void keys(py::dict data, std::initializer_list<std::string> allowed) {
    for (auto kv : data) {
        auto key = py::cast<std::string>(kv.first);
        if (std::find(allowed.begin(),allowed.end(),key)==allowed.end())
            throw py::value_error("Unknown scenario field: "+key);
    }
}
double number(py::dict d, const char* key, double fallback, double lo, double hi) {
    double n = d.contains(key) ? d[key].cast<double>() : fallback;
    if (!std::isfinite(n) || n < lo || n > hi) throw py::value_error(std::string("Out of range: ")+key);
    return n;
}
int integer(py::dict d, const char* key, int fallback, int lo, int hi) {
    int n = d.contains(key) ? d[key].cast<int>() : fallback;
    if (n < lo || n > hi) throw py::value_error(std::string("Out of range: ")+key);
    return n;
}
Vec position(py::dict d, Vec initial, int side, double radius) {
    return terrain({number(d,"x",initial.x,-4200,4200),number(d,"y",initial.y,-700,700)},radius,side);
}
void setup(Game& w, py::dict scenario) {
    keys(scenario,{"champions","turrets","minions"});
    if (scenario.contains("champions")) {
        auto pair = scenario["champions"].cast<std::array<py::dict,2>>();
        for (int i = 0; i < 2; ++i) {
            auto d = pair[i];
            keys(d,{"x","y","hp","xp","gold","cs","inventory","q_cd","w_cd","e_cd","r_cd","flash_cd"});
            auto& c = w.champ[i];
            c.pos = c.destination = position(d,c.pos,i,35);
            c.gold = number(d,"gold",500,0,1e9); c.cs = integer(d,"cs",0,0,99);
            c.xp = number(d,"xp",c.xp,0,1e9);
            c.level = std::upper_bound(xp_floor.begin(),xp_floor.end(),c.xp)-xp_floor.begin();
            const char* cds[] = {"q_cd","w_cd","e_cd","r_cd","flash_cd"};
            for (int k = 0; k < 5; ++k) c.ready[k] = number(d,cds[k],0,0,1e4);
            if (d.contains("inventory")) {
                auto inventory = d["inventory"].cast<std::vector<int>>();
                if (inventory.size()>6) throw py::value_error("Inventory exceeds six slots");
                for (size_t k = 0; k < inventory.size(); ++k) {
                    int id = inventory[k];
                    if (id<0 || id>=item_count) throw py::value_error("Invalid item ID");
                    c.inventory[k] = id; c.charges[k] = id==Refillable ? 2 : id==HealthPotion;
                }
            }
            c.refresh();
            c.hp = number(d,"hp",c.max_hp,eps,c.max_hp);
        }
    }
    if (scenario.contains("turrets")) {
        auto pair = scenario["turrets"].cast<std::array<py::dict,2>>();
        for (int i = 0; i < 2; ++i) {
            keys(pair[i],{"hp","ready"});
            w.towers[i].hp = number(pair[i],"hp",5000,eps,5000);
            w.towers[i].ready = number(pair[i],"ready",0,0,1e4);
        }
    }
    if (scenario.contains("minions")) for (auto d : scenario["minions"].cast<std::vector<py::dict>>()) {
        keys(d,{"side","kind","x","y","hp","ready"});
        int team = integer(d,"side",0,0,1), kind = integer(d,"kind",Melee,Melee,Cannon);
        w.add_minion(team,kind,position(d,{},team,25),number(d,"hp",minion_stats[kind-Melee].hp,
                                                            eps,minion_stats[kind-Melee].hp));
        w.minions.back().ready = number(d,"ready",0,0,1e4);
    }
    w.remember();
}

template<class T> py::array_t<T> zeros(std::initializer_list<py::ssize_t> dimensions) {
    py::array_t<T> array(dimensions);
    std::fill_n(array.mutable_data(),array.size(),T{});
    return array;
}
struct Batch {
    int workers, games, initial_minions;
    Game initial;
    std::vector<Game> worlds;
    std::mutex mutex;
    static Rules rules(double limit, int level, bool shop) {
        if (!(limit>0 && limit<std::numeric_limits<int>::max()/hz) || level<1 || level>11)
            throw py::value_error("Expected finite positive max_time within tick range and start_level in [1,11]");
        return {limit,level,shop};
    }
    Batch(int count, uint64_t seed, int threads, double limit, int level, bool shop, py::dict scenario)
        : workers(std::min(count,threads)),games(count),initial(rules(limit,level,shop),seed) {
        if (games<1 || threads<1) throw py::value_error("games and threads must be positive");
        setup(initial,scenario);
        initial_minions = initial.minions.size();
        worlds.assign(games,initial);
        for (int i = 0; i < games; ++i) worlds[i].seed += i*0x9e3779b97f4a7c15ULL;
    }
    py::dict masks() {
        std::lock_guard<std::mutex> lock(mutex);
        auto cmd = zeros<bool>({2*games,Commands}), shop = zeros<bool>({2*games,item_count});
        for (int r = 0; r < 2*games; ++r) {
            auto a = worlds[r/2].legal(r%2); std::copy(a.begin(),a.end(),cmd.mutable_data(r,0));
            auto b = worlds[r/2].shop_mask(r%2); std::copy(b.begin(),b.end(),shop.mutable_data(r,0));
        }
        py::dict out;
        out["legal_cmd"] = cmd; out["legal_shop"] = shop;
        return out;
    }
    py::dict observation(bool truth) {
        std::lock_guard<std::mutex> lock(mutex);
        int rows = 2*games, width = 32;
        for (const auto& w : worlds) {
            // Public clock bounds the number ever spawned. Up to two live missiles
            // per minion, even if its source has died. Padding cannot disclose fog.
            int born = initial_minions+12*w.wave+2*(w.wave/3);
            width = std::max(width,16+3*born);
        }
        auto g = zeros<float>({rows,global::count}), f = zeros<float>({rows,2,fighter::count});
        auto e = zeros<float>({rows,width,entity::count});
        auto fm = zeros<bool>({rows,2}), em = zeros<bool>({rows,width});
        auto cmd = zeros<bool>({rows,truth ? 0 : int(Commands)}), shop = zeros<bool>({rows,truth ? 0 : item_count});
        auto gp = g.mutable_data(), fp = f.mutable_data(), ep = e.mutable_data();
        auto fmp = fm.mutable_data(), emp = em.mutable_data(), cp = cmd.mutable_data(), sp = shop.mutable_data();
        #pragma omp parallel for num_threads(workers) if(workers>1) schedule(static)
        for (int r = 0; r < rows; ++r) {
            Row row{gp+r*global::count,fp+r*2*fighter::count,ep+r*width*entity::count,
                    fmp+r*2,emp+r*width,truth ? nullptr : cp+r*Commands,truth ? nullptr : sp+r*item_count};
            observe(worlds[r/2],r%2,truth,row);
        }
        py::dict out;
        out["global"] = g; out["fighters"] = f; out["fighter_mask"] = fm;
        out["entities"] = e; out["entity_mask"] = em;
        if (!truth) { out["legal_cmd"] = cmd; out["legal_shop"] = shop; }
        return out;
    }
    py::tuple step(py::array input) {
        if (input.dtype().kind()!='i' && input.dtype().kind()!='u') throw py::value_error("Expected integer actions");
        if (!((input.ndim()==3 && input.shape(0)==games && input.shape(1)==2 && input.shape(2)==4)
              || (input.ndim()==2 && input.shape(0)==2*games && input.shape(1)==4)))
            throw py::value_error("Expected actions [games,2,4] or [2*games,4]");
        py::array_t<int64_t,py::array::c_style|py::array::forcecast> actions(input);
        auto p = actions.data();
        std::vector<Order> orders(2*games);
        for (auto& o : orders) {
            if (p[0]<0 || p[0]>=Commands || p[1]<0 || p[1]>=directions || p[2]<0 || p[2]>=distances ||
                p[3]<0 || p[3]>=item_count) throw py::value_error("Action factor out of range");
            o = {int(p[0]),int(p[1]),int(p[2]),int(p[3])}; p += 4;
        }
        auto done = zeros<bool>({games}); auto score = zeros<float>({games});
        auto dp = done.mutable_data(); auto sp = score.mutable_data();
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mutex);
            #pragma omp parallel for num_threads(workers) if(workers>1) schedule(static)
            for (int i = 0; i < games; ++i) {
                auto& w = worlds[i];
                w.step(&orders[i*2]); dp[i] = bool(w.result); sp[i] = w.score;
            }
        }
        return py::make_tuple(done,score);
    }
    py::dict status(int index) {
        std::lock_guard<std::mutex> lock(mutex);
        if (index<0 || index>=games) throw py::index_error();
        const auto& w = worlds[index];
        py::dict d;
        d["time"] = w.now; d["wave"] = w.wave; d["result"] = results[w.result]; d["score"] = w.score;
        return d;
    }
    void reset_done() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& w : worlds) if (w.result) {
            auto seed = w.seed+0x61c8864680b583ebULL;
            w = initial; w.seed = seed;
        }
    }
};
}

PYBIND11_MODULE(_toplane,m) {
    py::class_<Batch>(m,"Batch")
        .def(py::init<int,uint64_t,int,double,int,bool,py::dict>(),py::arg("games")=1,py::arg("seed")=0,
             py::arg("threads")=1,py::arg("max_time")=900.,py::arg("start_level")=1,
             py::arg("enable_shop")=true,py::arg("scenario")=py::dict())
        .def("obs",[](Batch& b){return b.observation(false);})
        .def("priv_obs",[](Batch& b){return b.observation(true);})
        .def("legal_mask",&Batch::masks).def("batch_step",&Batch::step).def("reset_done",&Batch::reset_done)
        .def("status",&Batch::status,py::arg("game")=0);
    m.attr("COMMANDS") = command_names; m.attr("DIRECTIONS") = directions; m.attr("DISTANCES") = distances;
    m.attr("DT") = decision_ticks/hz;
    py::dict names, scales;
    names["global"] = global_names; names["fighters"] = fighter_names; names["entities"] = entity_names;
    scales["global"] = global_scales; scales["fighters"] = fighter_scales; scales["entities"] = entity_scales;
    m.attr("FIELDS") = names; m.attr("SCALES") = scales;
    m.attr("KINDS") = py::make_tuple("TURRET","MELEE","CASTER","CANNON","TOWER_SHOT","CASTER_SHOT","CANNON_SHOT","W","BUSH","TETHER");
    py::list catalog;
    for (auto& item : items) {
        py::dict d;
        d["name"] = item.name; d["price"] = item.price; d["ad"] = item.ad; d["hp"] = item.hp;
        d["armor"] = item.armor; d["speed"] = item.speed; d["haste"] = item.haste;
        py::list parts; for (int p : item.parts) if (p>=0) parts.append(p);
        d["parts"] = parts; catalog.append(d);
    }
    m.attr("ITEMS") = catalog;
    py::dict map;
    py::list upper, lower, hitboxes;
    for (double x : {-4200.,-2300.,-1050.,-700.,0.,700.,1050.,2300.,4200.}) {
        upper.append(py::make_tuple(x,wall(x,true))); lower.append(py::make_tuple(x,wall(x,false)));
    }
    for (const auto& s : shapes)
        hitboxes.append(py::make_tuple(s.circle,s.lo,s.hi,s.near_half,s.far_half,s.sweet_from,
                                       s.center,s.radius,s.sweet_radius));
    map["upper"] = upper; map["lower"] = lower; map["q_shapes"] = hitboxes;
    map["fountain_x"] = fountain(0).x; map["fountain_radius"] = 290; map["tower_radius"] = tower_radius;
    m.attr("MAP") = map;
}
