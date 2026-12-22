// Pilot driver for the UMBP two-window SSD extent patch (ROCm/mori #920).
//
// One process = one arm (it is built twice, against the base and the patched
// tree, with identical flags).  It starts an in-process master and one
// SSD-medium DistributedClient over local NVMe (direct I/O, io_uring), writes
// KV (2,912,256 B) and indexer (667,392 B) objects, then times BatchGetRanges
// of layer groups into registered HBM on ONE GPU.
//
// Geometry (derived, not captured from a live replay): 79 per-layer slices per
// object (78 target + 1 packed draft at the end), KV 36,864 B/layer, indexer
// 8,448 B/layer.  SGLang main linker_pool_assembler.py emits group 0 as
// layer 0, draft, layers 1..7 (draft second in wire order); later groups are
// contiguous layers.  Destinations are per-layer HBM buffers, row-strided.
//
// Output: one CSV row per reader per trial, with the /proc/diskstats deltas of
// the trial window (whole node: nvme*n1 summed, and the dm volume under --dir).

#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "umbp/common/config.h"
#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/umbp_client.h"

using namespace mori::umbp;
namespace fs = std::filesystem;

namespace {

constexpr size_t kLayers = 78;  // target layers; the draft is layer 78
constexpr size_t kKvLayer = 36864, kKvObj = 79 * kKvLayer;  // 2,912,256
constexpr size_t kIxLayer = 8448, kIxObj = 79 * kIxLayer;   // 667,392
constexpr size_t kSlots = 17;                               // HBM layer buffers: 0..15 + draft
constexpr size_t kDraftSlot = 16;

#define HIP_OK(x)                                                              \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      std::fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

uint64_t Mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
// Object bytes are a function of (object id, 8-byte word), so any slice is checkable.
void Fill(uint64_t id, char* out, size_t size) {
  for (size_t w = 0; w * 8 < size; ++w) {
    const uint64_t v = Mix(id * 1000003ULL + w);
    std::memcpy(out + w * 8, &v, std::min<size_t>(8, size - w * 8));
  }
}

struct Disk {
  uint64_t ios = 0, sectors = 0;
};
struct DiskSnap {
  Disk nvme, dm;
};
unsigned g_dm_major = 0, g_dm_minor = 0;
DiskSnap Snap() {
  DiskSnap s;
  std::ifstream f("/proc/diskstats");
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    unsigned maj, min;
    std::string name;
    uint64_t rd_ios, rd_merges, rd_sectors;
    if (!(is >> maj >> min >> name >> rd_ios >> rd_merges >> rd_sectors)) continue;
    if (name.rfind("nvme", 0) == 0 && name.find('p') == std::string::npos &&
        name.size() >= 7 && name.substr(name.size() - 2) == "n1") {
      s.nvme.ios += rd_ios;
      s.nvme.sectors += rd_sectors;
    }
    if (maj == g_dm_major && min == g_dm_minor) s.dm = Disk{rd_ios, rd_sectors};
  }
  return s;
}

// One range of one object kind: object offset, length, HBM layer slot.
struct Range {
  size_t offset, size, slot;
};
struct Shape {
  std::string name;
  std::vector<Range> kv, ix;  // ix empty: KV keys only
};

std::vector<Range> Layers(const std::vector<size_t>& layers, size_t layer_bytes) {
  std::vector<Range> out;
  for (size_t l : layers) {
    const bool draft = l == kLayers;
    out.push_back({l * layer_bytes, layer_bytes, draft ? kDraftSlot : l % 16});
  }
  return out;
}

Shape MakeShape(const std::string& name) {
  Shape s{name, {}, {}};
  if (name == "group0") {  // layer 0, its draft, layers 1..7: SGLang's order
    const std::vector<size_t> order = {0, kLayers, 1, 2, 3, 4, 5, 6, 7};
    s.kv = Layers(order, kKvLayer);
    s.ix = Layers(order, kIxLayer);
  } else if (name == "group1") {
    s.kv = Layers({8, 9, 10, 11, 12, 13, 14, 15}, kKvLayer);
    s.ix = Layers({8, 9, 10, 11, 12, 13, 14, 15}, kIxLayer);
  } else if (name == "nodraft") {
    s.kv = Layers({0, 1, 2, 3, 4, 5, 6, 7}, kKvLayer);
    s.ix = Layers({0, 1, 2, 3, 4, 5, 6, 7}, kIxLayer);
  } else if (name.rfind("synth", 0) == 0) {
    // synth<gap>: KV only, 8 head layers then one 36,864 B tail `gap` bytes later (SYNTHETIC).
    const size_t gap = std::stoull(name.substr(5));
    s.kv = Layers({0, 1, 2, 3, 4, 5, 6, 7}, kKvLayer);
    const size_t tail = std::min(8 * kKvLayer + gap, kKvObj - kKvLayer);
    s.kv.insert(s.kv.begin() + 1, Range{tail, kKvLayer, kDraftSlot});
  }
  return s;
}

struct Config {
  std::string shape;
  size_t batch;   // keys of each kind per reader per call (in-flight depth)
  size_t readers;
  bool shared;    // readers ask for the SAME keys (TP ranks) vs distinct keys
};

struct Hbm {
  char* kv = nullptr;
  char* ix = nullptr;
  size_t rows = 0;
  uintptr_t Dst(bool is_kv, size_t slot, size_t row) const {
    const size_t layer = is_kv ? kKvLayer : kIxLayer;
    return reinterpret_cast<uintptr_t>((is_kv ? kv : ix) + (slot * rows + row) * layer);
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string dir = "/nvme/pilot", out_path = "/tmp/pilot.csv", arm = "x", plan = "full";
  size_t pairs = 2048;
  int trials = 30, warmup = 3, device = 0;
  for (int a = 1; a + 1 < argc; a += 2) {
    const std::string k = argv[a], v = argv[a + 1];
    if (k == "--dir") dir = v;
    else if (k == "--out") out_path = v;
    else if (k == "--arm") arm = v;
    else if (k == "--pairs") pairs = std::stoull(v);
    else if (k == "--trials") trials = std::stoi(v);
    else if (k == "--plan") plan = v;
    else if (k == "--device") device = std::stoi(v);
  }
  std::vector<Config> configs;
  if (plan == "full" || plan == "shapes") {
    for (const char* shape : {"group0", "group1", "nodraft"}) {
      for (size_t batch : {16, 64, 256}) {
        configs.push_back({shape, batch, 1, false});
        configs.push_back({shape, batch, 4, true});
      }
      configs.push_back({shape, 64, 4, false});
    }
  }
  if (plan == "full" || plan == "gaps") {
    for (size_t gap : {0, 4096, 16384, 32768, 65536, 131072, 262144, 1048576, 2580480}) {
      configs.push_back({"synth" + std::to_string(gap), 64, 1, false});
    }
  }
  if (plan == "smoke") configs = {{"group0", 16, 1, false}, {"group1", 16, 1, false}};

  fs::remove_all(dir);
  fs::create_directories(dir + "/d0");
  fs::create_directories(dir + "/d1");
  struct stat st {};
  stat(dir.c_str(), &st);
  g_dm_major = major(st.st_dev);
  g_dm_minor = minor(st.st_dev);

  MasterServerConfig master_cfg;
  master_cfg.listen_address = "0.0.0.0:0";
  master_cfg.registry_config.heartbeat_ttl = std::chrono::seconds(4);
  MasterServer master(std::move(master_cfg));
  std::thread master_thread([&] { master.Run(); });
  for (int i = 0; i < 100 && master.GetBoundPort() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  UMBPConfig config;
  config.dram.use_hugepages = false;
  config.dram.capacity_bytes = 8 << 20;
  config.ssd.storage_dir = dir + "/d0," + dir + "/d1";  // two shards (one striped volume)
  config.ssd.capacity_bytes = 64ULL << 30;
  config.ssd.io.backend = UMBPIoBackend::IoUring;
  config.ssd.direct_io = true;
  config.ssd.verify_crc = false;
  config.ssd.tier_io_threads = 4;
  UMBPDistributedConfig d;
  d.master_config.node_id = "pilot-" + arm;
  d.master_config.node_address = "127.0.0.1";
  d.master_config.master_address = "localhost:" + std::to_string(master.GetBoundPort());
  d.io_engine.host = "0.0.0.0";
  d.io_engine.port = 0;
  d.auto_peer_service_port = true;
  d.ranged_scratch_size = 256ULL << 20;
  d.cache_remote_fetches = false;
  d.medium = UMBPMedium::SSD;
  config.distributed = std::move(d);
  std::string err;
  if (!config.Validate(&err)) {
    std::fprintf(stderr, "config: %s\n", err.c_str());
    return 2;
  }
  auto client = CreateUMBPClient(config);
  if (!client || !client->SupportsRangedIO()) {
    std::fprintf(stderr, "client did not come up with ranged I/O\n");
    return 2;
  }

  // ---- write the objects ----
  const auto t_put = std::chrono::steady_clock::now();
  {
    std::vector<char> kv(kKvObj), ix(kIxObj);
    for (size_t p = 0; p < pairs; ++p) {
      Fill(2 * p, kv.data(), kKvObj);
      Fill(2 * p + 1, ix.data(), kIxObj);
      const auto ok = client->BatchPut(
          {"kv-" + std::to_string(p), "ix-" + std::to_string(p)},
          {reinterpret_cast<uintptr_t>(kv.data()), reinterpret_cast<uintptr_t>(ix.data())},
          {kKvObj, kIxObj});
      if (ok.size() != 2 || !ok[0] || !ok[1]) {
        std::fprintf(stderr, "put failed at pair %zu\n", p);
        return 2;
      }
    }
    client->Flush();
  }
  std::fprintf(stderr, "[pilot %s] wrote %zu pairs (%.2f GB) in %.1f s\n", arm.c_str(), pairs,
               pairs * double(kKvObj + kIxObj) / 1e9,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t_put).count());

  // ---- HBM destinations, one region per reader ----
  HIP_OK(hipSetDevice(device));
  size_t max_rows = 0, max_readers = 0;
  for (const auto& c : configs) {
    max_rows = std::max(max_rows, c.batch);
    max_readers = std::max(max_readers, c.readers);
  }
  std::vector<Hbm> hbm(max_readers);
  for (auto& h : hbm) {
    h.rows = max_rows;
    const size_t kv_bytes = kSlots * max_rows * kKvLayer, ix_bytes = kSlots * max_rows * kIxLayer;
    HIP_OK(hipMalloc(&h.kv, kv_bytes));
    HIP_OK(hipMalloc(&h.ix, ix_bytes));
    if (!client->RegisterMemory(reinterpret_cast<uintptr_t>(h.kv), kv_bytes,
                                mori::io::MemoryLocationType::GPU, device) ||
        !client->RegisterMemory(reinterpret_cast<uintptr_t>(h.ix), ix_bytes,
                                mori::io::MemoryLocationType::GPU, device)) {
      std::fprintf(stderr, "RegisterMemory failed\n");
      return 2;
    }
  }

  std::FILE* out = std::fopen(out_path.c_str(), "w");
  std::fprintf(out,
               "arm,shape,batch,readers,shared,trial,reader,latency_us,ok_keys,logical_bytes,"
               "nvme_read_bytes,nvme_read_ios,dm_read_bytes,dm_read_ios,verified\n");

  size_t cursor = 0;  // rotates through the key pool so a trial never rereads a fresh key
  for (const auto& c : configs) {
    const Shape shape = MakeShape(c.shape);
    const bool with_ix = !shape.ix.empty();
    size_t logical_per_reader = 0;
    for (const auto& r : shape.kv) logical_per_reader += r.size * c.batch;
    for (const auto& r : shape.ix) logical_per_reader += r.size * c.batch;
    const size_t key_sets = c.shared ? 1 : c.readers;

    for (int t = -warmup; t < trials; ++t) {
      // Key sets for this trial.
      std::vector<std::vector<size_t>> pick(c.readers);
      for (size_t s = 0; s < key_sets; ++s) {
        for (size_t b = 0; b < c.batch; ++b) pick[s].push_back((cursor + b) % pairs);
        cursor = (cursor + c.batch) % pairs;
      }
      for (size_t r = 1; r < c.readers && c.shared; ++r) pick[r] = pick[0];

      // Requests per reader (built outside the timed window).
      struct Req {
        std::vector<std::string> keys;
        std::vector<std::vector<uintptr_t>> dsts;
        std::vector<std::vector<size_t>> sizes, offsets;
      };
      std::vector<Req> reqs(c.readers);
      for (size_t r = 0; r < c.readers; ++r) {
        for (size_t row = 0; row < c.batch; ++row) {
          const size_t p = pick[r][row];
          for (int kind = 0; kind < (with_ix ? 2 : 1); ++kind) {
            const bool is_kv = kind == 0;
            const auto& ranges = is_kv ? shape.kv : shape.ix;
            reqs[r].keys.push_back((is_kv ? "kv-" : "ix-") + std::to_string(p));
            reqs[r].dsts.emplace_back();
            reqs[r].sizes.emplace_back();
            reqs[r].offsets.emplace_back();
            for (const auto& rg : ranges) {
              reqs[r].dsts.back().push_back(hbm[r].Dst(is_kv, rg.slot, row));
              reqs[r].sizes.back().push_back(rg.size);
              reqs[r].offsets.back().push_back(rg.offset);
            }
          }
        }
      }

      std::vector<double> lat(c.readers, 0.0);
      std::vector<size_t> ok_keys(c.readers, 0);
      std::atomic<size_t> arrived{0};
      const DiskSnap before = Snap();
      std::vector<std::thread> threads;
      for (size_t r = 0; r < c.readers; ++r) {
        threads.emplace_back([&, r] {
          arrived.fetch_add(1);
          while (arrived.load() < c.readers) {
          }  // start together
          const auto t0 = std::chrono::steady_clock::now();
          const auto got = client->BatchGetRanges(reqs[r].keys, reqs[r].dsts, reqs[r].sizes,
                                                  reqs[r].offsets);
          lat[r] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                       .count();
          ok_keys[r] = static_cast<size_t>(std::count(got.begin(), got.end(), true));
        });
      }
      for (auto& th : threads) th.join();
      const DiskSnap after = Snap();

      // Verify the first measured trial of every config, every reader, every range.
      int verified = -1;
      if (t == 0) {
        verified = 1;
        HIP_OK(hipDeviceSynchronize());
        for (size_t r = 0; r < c.readers && verified; ++r) {
          for (size_t row = 0; row < c.batch && verified; ++row) {
            const size_t p = pick[r][row];
            for (int kind = 0; kind < (with_ix ? 2 : 1) && verified; ++kind) {
              const bool is_kv = kind == 0;
              std::vector<char> obj(is_kv ? kKvObj : kIxObj), got;
              Fill(2 * p + (is_kv ? 0 : 1), obj.data(), obj.size());
              for (const auto& rg : is_kv ? shape.kv : shape.ix) {
                got.resize(rg.size);
                HIP_OK(hipMemcpy(got.data(), reinterpret_cast<void*>(hbm[r].Dst(is_kv, rg.slot, row)),
                                 rg.size, hipMemcpyDeviceToHost));
                if (std::memcmp(got.data(), obj.data() + rg.offset, rg.size) != 0) verified = 0;
              }
            }
          }
        }
        // Poison the destinations so the next config cannot pass on stale bytes.
        for (auto& h : hbm) {
          HIP_OK(hipMemset(h.kv, 0xEE, kSlots * h.rows * kKvLayer));
          HIP_OK(hipMemset(h.ix, 0xEE, kSlots * h.rows * kIxLayer));
        }
        HIP_OK(hipDeviceSynchronize());
      }
      if (t < 0) continue;
      for (size_t r = 0; r < c.readers; ++r) {
        std::fprintf(out, "%s,%s,%zu,%zu,%d,%d,%zu,%.1f,%zu,%zu,%llu,%llu,%llu,%llu,%d\n",
                     arm.c_str(), c.shape.c_str(), c.batch, c.readers, c.shared ? 1 : 0, t, r,
                     lat[r], ok_keys[r], logical_per_reader,
                     (unsigned long long)((after.nvme.sectors - before.nvme.sectors) * 512),
                     (unsigned long long)(after.nvme.ios - before.nvme.ios),
                     (unsigned long long)((after.dm.sectors - before.dm.sectors) * 512),
                     (unsigned long long)(after.dm.ios - before.dm.ios), verified);
      }
      std::fflush(out);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::fprintf(stderr, "[pilot %s] %s b=%zu r=%zu shared=%d done\n", arm.c_str(),
                 c.shape.c_str(), c.batch, c.readers, c.shared ? 1 : 0);
  }
  std::fclose(out);
  client->Close();
  master.Shutdown();
  master_thread.join();
  fs::remove_all(dir);
  return 0;
}
