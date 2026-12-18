#ifndef CCLD_RETENTION_H
#define CCLD_RETENTION_H

// Host only. Start a single node-local rolling writer on first communicator
// registration, never from a loader constructor or a collective hot path.
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
class CcldRetention {
  int lease = -1;
  pid_t child = -1;
  pid_t owner = getpid();
  std::string endpoint;
  using Clock = std::chrono::steady_clock;

  static std::string hash(const std::string& key) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) h = (h ^ c) * 1099511628211ULL;
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
  }

  static unsigned number(const char* key) {
    const char* p = std::getenv(key);
    if (!p || !*p) throw "missing torchrun rank or size";
    uint64_t n = 0;
    for (; *p; ++p) {
      if (*p < '0' || *p > '9') throw "invalid torchrun rank or size";
      n = n * 10 + (*p - '0');
      if (n > INT_MAX) throw "invalid torchrun rank or size";
    }
    return static_cast<unsigned>(n);
  }

  static std::string option(const char* prefixed, const char* plain, const char* fallback) {
    const char* a = ncclGetEnv(prefixed);
    const char* b = ncclGetEnv(plain);
    if (a && b && std::strcmp(a, b) != 0) throw "conflicting retention settings";
    const char* value = a ? a : b ? b : fallback;
    if (!*value || std::strlen(value) > 32 ||
        std::strspn(value, "0123456789.") != std::strlen(value))
      throw "invalid retention setting";
    return value;
  }

  void start(const std::string& root, const std::string& sock, const std::string& node,
             const std::string& count, const std::string& seconds, const std::string& mib,
             const std::string& ops) {
    Dl_info info{};
    char resolved[PATH_MAX];
    if (!dladdr(reinterpret_cast<const void*>(&CcldRetention::hash), &info) ||
        !info.dli_fname || !realpath(info.dli_fname, resolved)) throw "cannot locate RCCL library";
    std::string dir(resolved);
    std::string script = dir.substr(0, dir.rfind('/')) + "/ccld-offline/collector.py";
    if (access(script.c_str(), R_OK)) throw "missing ccld-offline/collector.py beside librccl";

    // No shell, no fork-side application code, no inherited preload or
    // training variables. Use the rank's Python when it is the interpreter.
    std::string py = "python3";
#ifdef __linux__
    if (realpath("/proc/self/exe", resolved)) {
      const char* name = std::strrchr(resolved, '/');
      if (name && std::strncmp(name + 1, "python", 6) == 0 &&
          std::strspn(name + 7, "0123456789.") == std::strlen(name + 7)) py = resolved;
    }
#endif
    const char* argv[] = {py.c_str(), "-I", "-B", "-S", script.c_str(), root.c_str(),
                          sock.c_str(), node.c_str(), count.c_str(), seconds.c_str(),
                          mib.c_str(), ops.c_str(), nullptr};
    const char* ld = std::getenv("LD_LIBRARY_PATH");
    std::string libs = std::string("LD_LIBRARY_PATH=") + (ld ? ld : "");
    const char* env[] = {ld ? libs.c_str() : nullptr, nullptr};
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions)) throw "cannot initialize collector launch";
    int err = posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    if (!err) err = posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0);
#ifdef __linux__
    using CloseFrom = int (*)(posix_spawn_file_actions_t*, int);
    auto closeFrom = reinterpret_cast<CloseFrom>(dlsym(RTLD_DEFAULT, "posix_spawn_file_actions_addclosefrom_np"));
    if (!err && closeFrom) err = closeFrom(&actions, 3);
#endif
    pid_t pid = -1;
    if (!err) err = posix_spawnp(&pid, py.c_str(), &actions, nullptr,
                                 const_cast<char**>(argv), const_cast<char**>(env));
    posix_spawn_file_actions_destroy(&actions);
    if (err) throw "cannot launch Python 3 rolling collector";
    child = pid;
  }

  void openStore(const char* out) {
    char resolved[PATH_MAX];
    if (!realpath(out, resolved)) throw "create NCCL_CCLD_OUT_DIR before launching training";
    const std::string root = std::string(resolved) + "/ccld-recent";
    const auto ops = option("NCCL_CCLD_OFFLINE_KEEP_OPS", "CCLD_OFFLINE_KEEP_OPS", "0");
    const auto seconds = option("NCCL_CCLD_OFFLINE_KEEP_SECONDS", "CCLD_OFFLINE_KEEP_SECONDS",
                                ops == "0" ? "600" : "0");
    const auto mib = option("NCCL_CCLD_OFFLINE_MAX_MIB", "CCLD_OFFLINE_MAX_MIB", "256");
    unsigned index = 0, nodes = 1;
    if (std::getenv("WORLD_SIZE") || std::getenv("RANK") ||
        std::getenv("LOCAL_WORLD_SIZE") || std::getenv("LOCAL_RANK")) {
      unsigned world = number("WORLD_SIZE"), rank = number("RANK");
      unsigned local = number("LOCAL_WORLD_SIZE"), slot = number("LOCAL_RANK");
      if (!local || rank >= world || world % local || rank % local != slot)
        throw "inconsistent or non-uniform torchrun layout";
      nodes = world / local;
      index = rank / local;
    }
    const auto node = std::to_string(index), count = std::to_string(nodes);
    const std::string tmp = "/tmp/ccld-" + std::to_string(getuid()) + "-" + hash(root + "/" + node);
    const std::string sock = tmp + "/s" + hash(count + "/" + seconds + "/" + mib + "/" + ops);
    const bool leader = mkdir(tmp.c_str(), 0700) == 0;
    if (!leader && errno != EEXIST) throw "cannot create local collector directory";
    struct stat st{};
    if (lstat(tmp.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 077))
      throw "unsafe local collector directory";

    // POSIX record locks belong to the rank process, not its forked data
    // loaders. The kernel releases them even on SIGKILL. Keep across comms.
    lease = open((tmp + "/users").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    struct flock reader{};
    reader.l_type = F_RDLCK;
    reader.l_whence = SEEK_SET;
    if (lease < 0 || fcntl(lease, F_SETLK, &reader)) throw "cannot acquire local collector lease";
    if (leader) start(root, sock, node, count, seconds, mib, ops);
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    while (Clock::now() < deadline) {
      if (!lstat(sock.c_str(), &st) && S_ISSOCK(st.st_mode) && st.st_uid == getuid()) {
        endpoint = sock;
        if (leader)
          std::fprintf(stderr, "CCL-D rolling active: %s/rolling/node-%s/recent.sqlite "
                       "(seconds=%s, max_mib=%s per node, ops=%s)\n",
                       root.c_str(), node.c_str(), seconds.c_str(), mib.c_str(), ops.c_str());
        return;
      }
      if (child > 0 && waitpid(child, nullptr, WNOHANG) == child) {
        child = -1;
        throw "collector exited before READY";
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw "collector startup timed out; use a fresh output directory and consistent rank settings";
  }

  explicit CcldRetention(const char* out) noexcept {
    const char* reason = nullptr;
    try { openStore(out); }
    catch (const char* error) { reason = error; }
    catch (...) { reason = "collector initialization failed"; }
    if (reason) {
      if (lease >= 0) { close(lease); lease = -1; }
      std::fprintf(stderr, "CCL-D ERROR: %s. Rolling capture disabled, no full trace fallback.\n", reason);
    }
  }

 public:
  ~CcldRetention() {
    if (getpid() != owner) return;
    if (lease >= 0) close(lease);
    // Never hold up other ranks or wait indefinitely for a stalled disk.
    if (child > 0) {
      const auto until = Clock::now() + std::chrono::seconds(2);
      while (waitpid(child, nullptr, WNOHANG) == 0 && Clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  static bool select(const char*& out, const char*& socket) {
    if (!out || !*out) return true;  // Managed offline and online use their own socket.
    if (!ncclGetEnv("NCCL_CCLD_OFFLINE_KEEP_SECONDS") && !ncclGetEnv("NCCL_CCLD_OFFLINE_MAX_MIB") &&
        !ncclGetEnv("NCCL_CCLD_OFFLINE_KEEP_OPS") && !ncclGetEnv("CCLD_OFFLINE_KEEP_SECONDS") &&
        !ncclGetEnv("CCLD_OFFLINE_MAX_MIB") && !ncclGetEnv("CCLD_OFFLINE_KEEP_OPS")) return true;
    static CcldRetention session(out);
    out = nullptr;  // Never allow a requested rolling job to fall through to fopen.
    if (session.endpoint.empty() || session.owner != getpid()) return false;
    socket = session.endpoint.c_str();
    return true;
  }
};
} // namespace
#endif
