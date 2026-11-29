#ifndef NCCL_CCLD_STREAM_H_
#define NCCL_CCLD_STREAM_H_

#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

// Only the node writer owns the socket. Producers continue to use a bounded queue.
class CcldNodeStream {
  using Clock = std::chrono::steady_clock;
  int fd = -1;

  static int millisecondsLeft(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline) return 0;
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()) + 1;
  }

  bool waitWritable(Clock::time_point deadline) {
    while (const int left = millisecondsLeft(deadline)) {
      pollfd wake{fd, POLLOUT, 0};
      const int result = poll(&wake, 1, left);
      if (result > 0) return (wake.revents & (POLLOUT | POLLERR | POLLHUP)) != 0;
      if (result == 0 || errno != EINTR) break;
    }
    return false;
  }

 public:
  CcldNodeStream() = default;
  CcldNodeStream(const CcldNodeStream&) = delete;
  CcldNodeStream& operator=(const CcldNodeStream&) = delete;
  ~CcldNodeStream() { close(); }

  bool open(const char* path) {
    close();
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (!path || std::strlen(path) >= sizeof(address.sun_path)) return false;
    std::strcpy(address.sun_path, path);
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
#ifndef MSG_NOSIGNAL
    int noSignal = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSignal, sizeof(noSignal)) != 0) {
      close();
      return false;
    }
#endif
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
      close();
      return false;
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    while (millisecondsLeft(deadline)) {
      if (connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0 || errno == EISCONN)
        return true;
      if (errno == EINPROGRESS || errno == EALREADY) {
        int error = 0;
        socklen_t size = sizeof(error);
        if (waitWritable(deadline) && getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) == 0 && error == 0)
          return true;
        break;
      }
      if (errno == EINTR) continue;
      // On Linux an AF_UNIX listener with a full backlog returns EAGAIN
      // without initiating a connection. Retry connect on the same socket.
      if (errno != EAGAIN && errno != EWOULDBLOCK) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    close();
    return false;
  }

  bool write(const void* data, size_t bytes) {
    const char* cursor = static_cast<const char*>(data);
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    while (bytes && millisecondsLeft(deadline)) {
#ifdef MSG_NOSIGNAL
      const ssize_t written = send(fd, cursor, bytes, MSG_NOSIGNAL);
#else
      const ssize_t written = send(fd, cursor, bytes, 0);
#endif
      if (written > 0) {
        cursor += written;
        bytes -= static_cast<size_t>(written);
      } else if (written < 0 && errno == EINTR) {
        continue;
      } else if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        if (!waitWritable(deadline)) return false;
      } else {
        return false;
      }
    }
    return bytes == 0;
  }

  void close() {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
};

#endif
