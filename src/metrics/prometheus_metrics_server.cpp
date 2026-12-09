// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

#include "mori/metrics/prometheus_metrics_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

#include "mori/utils/mori_log.hpp"

namespace mori {
namespace metrics {

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

MetricsServer::MetricsServer(int port) : port_(port) {
  ModuleLogger::GetInstance().InitModule(modules::METRICS);

  server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd_ < 0) {
    throw std::runtime_error("[metrics] socket() failed: " + std::string(std::strerror(errno)));
  }

  int opt = 1;
  ::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(static_cast<uint16_t>(port_));

  if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(server_fd_);
    server_fd_ = -1;
    throw std::runtime_error("[metrics] bind() on port " + std::to_string(port_) +
                             " failed: " + std::strerror(errno));
  }

  // A burst of connections beyond the queue loses SYNs, which TCP resends only
  // after a second.
  if (::listen(server_fd_, SOMAXCONN) < 0) {
    ::close(server_fd_);
    server_fd_ = -1;
    throw std::runtime_error("[metrics] listen() failed: " + std::string(std::strerror(errno)));
  }

  running_.store(true, std::memory_order_relaxed);
  accept_thread_ = std::thread(&MetricsServer::acceptLoop, this);

  MORI_INFO(modules::METRICS, "Prometheus metrics server listening on http://0.0.0.0:{}/metrics",
            port_);
}

MetricsServer::~MetricsServer() {
  running_.store(false, std::memory_order_relaxed);
  // shutdown() reliably unblocks accept() on Linux; close() alone does not. Close only once the
  // accept thread has exited: it reads server_fd_, and a closed descriptor's number can be
  // handed out again at once.
  if (server_fd_ >= 0) ::shutdown(server_fd_, SHUT_RDWR);
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  // No connection arrives any more: cut the ones in flight short and wait for
  // their threads, which use this object.
  std::list<std::unique_ptr<Connection>> connections;
  {
    std::lock_guard<std::mutex> lk(conn_mutex_);
    for (auto& conn : connections_) {
      if (conn->fd >= 0) ::shutdown(conn->fd, SHUT_RDWR);
    }
    connections.swap(connections_);
  }
  for (auto& conn : connections) conn->thread.join();
  if (server_fd_ >= 0) {
    ::close(server_fd_);
    server_fd_ = -1;
  }
  MORI_INFO(modules::METRICS, "Prometheus metrics server stopped");
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

std::string MetricsServer::SanitizeName(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
      c = '_';
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Public metric update API
// ---------------------------------------------------------------------------

void MetricsServer::setGauge(std::string_view name, std::string_view help, double value) {
  std::lock_guard<std::mutex> lk(mutex_);
  auto& entry = gauges_[std::string(name)];
  entry.help = help;
  entry.value = value;
}

void MetricsServer::addCounter(std::string_view name, std::string_view help, double delta) {
  std::lock_guard<std::mutex> lk(mutex_);
  auto& entry = counters_[std::string(name)];
  entry.help = help;
  entry.value += delta;
}

void MetricsServer::observe(std::string_view name, std::string_view help,
                            const std::vector<double>& bounds, double value) {
  std::lock_guard<std::mutex> lk(mutex_);
  auto key = std::string(name);
  auto it = histograms_.find(key);

  if (it == histograms_.end()) {
    // First observation: initialise the histogram layout.
    HistogramEntry entry;
    entry.help = help;
    entry.bounds = bounds;
    entry.bucket_counts.assign(bounds.size(), 0u);
    histograms_.emplace(key, std::move(entry));
    it = histograms_.find(key);
  }

  HistogramEntry& h = it->second;

  // Increment all cumulative buckets whose upper bound >= value.
  for (std::size_t i = 0; i < h.bounds.size(); ++i) {
    if (value <= h.bounds[i]) {
      h.bucket_counts[i]++;
    }
  }
  h.count++;
  h.sum += value;
}

// ---------------------------------------------------------------------------
// Labeled metric API
// ---------------------------------------------------------------------------

static std::string FormatLabels(
    const mori::metrics::MetricsServer::Labels& labels);  // forward decl

void MetricsServer::observe(std::string_view name, std::string_view help, const Labels& labels,
                            const std::vector<double>& bounds, double value) {
  auto label_str = FormatLabels(labels);
  std::lock_guard<std::mutex> lk(mutex_);
  auto& family = labeled_histograms_[std::string(name)];
  family.help = help;
  auto& s = family.series[label_str];
  if (s.bounds.empty()) {
    s.bounds = bounds;
    s.bucket_counts.assign(bounds.size(), 0u);
  }
  // Increment all cumulative buckets whose upper bound >= value.
  for (std::size_t i = 0; i < s.bounds.size(); ++i) {
    if (value <= s.bounds[i]) s.bucket_counts[i]++;
  }
  s.count++;
  s.sum += value;
}

void MetricsServer::observeAggregated(std::string_view name, std::string_view help,
                                      const Labels& labels, const std::vector<double>& bounds,
                                      const std::vector<uint64_t>& bucket_counts, uint64_t count,
                                      double sum) {
  auto label_str = FormatLabels(labels);
  std::lock_guard<std::mutex> lk(mutex_);
  auto& family = labeled_histograms_[std::string(name)];
  family.help = help;
  auto& s = family.series[label_str];
  if (s.bounds.empty()) {
    s.bounds = bounds;
    s.bucket_counts.assign(bounds.size(), 0u);
  } else if (s.bounds.size() != bounds.size()) {
    // Strengthens the silent first-write-wins of observe() so a layout drift
    // between caller and stored series surfaces as a log line instead of
    // corrupting bucket counts.
    static std::once_flag bounds_once;
    std::call_once(bounds_once, [&]() {
      MORI_METRICS_WARN(
          "[Master] observeAggregated: bounds size mismatch for '{}' "
          "(stored={}, incoming={}) — first write wins, sample dropped",
          std::string(name), s.bounds.size(), bounds.size());
    });
    return;
  }
  if (bucket_counts.size() != s.bucket_counts.size()) {
    // Defensive: caller bounds.size() matched but bucket_counts.size() did
    // not.  Independent once_flag so this drift signal does not get shadowed
    // by the bounds-mismatch WARN above (different root causes — proto
    // arity drift vs. caller-side desync — deserve their own first-occurrence
    // log line).
    static std::once_flag bucket_counts_once;
    std::call_once(bucket_counts_once, [&]() {
      MORI_METRICS_WARN(
          "[Master] observeAggregated: bucket_counts size mismatch for '{}' "
          "(stored={}, incoming={}) — sample dropped",
          std::string(name), s.bucket_counts.size(), bucket_counts.size());
    });
    return;
  }
  for (std::size_t i = 0; i < bucket_counts.size(); ++i) {
    s.bucket_counts[i] += bucket_counts[i];
  }
  s.count += count;
  s.sum += sum;
}

static std::string FormatLabels(const mori::metrics::MetricsServer::Labels& labels) {
  if (labels.empty()) return "";
  std::string s = "{";
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (i > 0) s += ",";
    s += labels[i].first + "=\"" + labels[i].second + "\"";
  }
  s += "}";
  return s;
}

namespace {

// Render a metric value for the exposition format.
//
// `ostream <<` on a double defaults to six significant digits, which turns a
// byte total into 8.58993e+09 and throws away everything past the seventh
// digit.  Counters and gauges here carry exact byte counts and key counts, so
// an integral value is printed as an integer and only a genuinely fractional
// one (a *_seconds_total) falls back to full round-trip precision.
std::string FormatValue(double v) {
  if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e18) {
    return std::to_string(static_cast<long long>(v));
  }
  std::ostringstream ss;
  ss << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
  return ss.str();
}

}  // namespace

void MetricsServer::addCounter(std::string_view name, std::string_view help, const Labels& labels,
                               double delta) {
  auto label_str = FormatLabels(labels);
  std::lock_guard<std::mutex> lk(mutex_);
  auto& family = labeled_counters_[std::string(name)];
  family.help = help;
  family.series[label_str] += delta;
}

void MetricsServer::setGauge(std::string_view name, std::string_view help, const Labels& labels,
                             double value) {
  auto label_str = FormatLabels(labels);
  std::lock_guard<std::mutex> lk(mutex_);
  auto& family = labeled_gauges_[std::string(name)];
  family.help = help;
  family.series[label_str] = value;
}

// ---------------------------------------------------------------------------
// Serialisation (Prometheus text format 0.0.4)
// ---------------------------------------------------------------------------

std::string MetricsServer::SerializeMaps(
    const std::map<std::string, GaugeEntry>& gauges,
    const std::map<std::string, CounterEntry>& counters,
    const std::map<std::string, HistogramEntry>& histograms,
    const std::map<std::string, LabeledGaugeFamily>& labeled_gauges,
    const std::map<std::string, LabeledCounterFamily>& labeled_counters,
    const std::map<std::string, LabeledHistogramFamily>& labeled_histograms) {
  std::ostringstream out;

  // Gauges
  for (const auto& [name, g] : gauges) {
    out << "# HELP " << name << " " << g.help << "\n";
    out << "# TYPE " << name << " gauge\n";
    out << name << " " << FormatValue(g.value) << "\n\n";
  }

  // Counters
  for (const auto& [name, c] : counters) {
    out << "# HELP " << name << " " << c.help << "\n";
    out << "# TYPE " << name << " counter\n";
    out << name << " " << FormatValue(c.value) << "\n\n";
  }

  // Labeled gauges
  for (const auto& [name, family] : labeled_gauges) {
    out << "# HELP " << name << " " << family.help << "\n";
    out << "# TYPE " << name << " gauge\n";
    for (const auto& [label_str, value] : family.series) {
      out << name << label_str << " " << FormatValue(value) << "\n";
    }
    out << "\n";
  }

  // Labeled counters
  for (const auto& [name, family] : labeled_counters) {
    out << "# HELP " << name << " " << family.help << "\n";
    out << "# TYPE " << name << " counter\n";
    for (const auto& [label_str, value] : family.series) {
      out << name << label_str << " " << FormatValue(value) << "\n";
    }
    out << "\n";
  }

  // Histograms
  for (const auto& [name, h] : histograms) {
    out << "# HELP " << name << " " << h.help << "\n";
    out << "# TYPE " << name << " histogram\n";

    // Explicit upper-bound buckets (already cumulative in bucket_counts).
    for (std::size_t i = 0; i < h.bounds.size(); ++i) {
      out << name << "_bucket{le=\"" << h.bounds[i] << "\"} " << h.bucket_counts[i] << "\n";
    }
    // +Inf bucket == total observation count.
    out << name << "_bucket{le=\"+Inf\"} " << h.count << "\n";
    out << name << "_sum " << FormatValue(h.sum) << "\n";
    out << name << "_count " << h.count << "\n\n";
  }

  // Labeled histograms
  for (const auto& [name, family] : labeled_histograms) {
    out << "# HELP " << name << " " << family.help << "\n";
    out << "# TYPE " << name << " histogram\n";
    for (const auto& [label_str, h] : family.series) {
      // label_str is "{k=\"v\",...}" or ""; strip "}" to insert le label.
      std::string bucket_prefix =
          label_str.empty() ? "{" : label_str.substr(0, label_str.size() - 1) + ",";
      for (std::size_t i = 0; i < h.bounds.size(); ++i) {
        out << name << "_bucket" << bucket_prefix << "le=\"" << h.bounds[i] << "\"} "
            << h.bucket_counts[i] << "\n";
      }
      out << name << "_bucket" << bucket_prefix << "le=\"+Inf\"} " << h.count << "\n";
      out << name << "_sum" << label_str << " " << FormatValue(h.sum) << "\n";
      out << name << "_count" << label_str << " " << h.count << "\n";
    }
    out << "\n";
  }

  return out.str();
}

// ---------------------------------------------------------------------------
// HTTP server internals
// ---------------------------------------------------------------------------

void MetricsServer::acceptLoop() {
  while (running_.load(std::memory_order_relaxed)) {
    int client_fd = ::accept(server_fd_, nullptr, nullptr);
    if (client_fd < 0) {
      // Either the server fd was closed (shutdown) or a transient error.
      if (!running_.load(std::memory_order_relaxed)) break;
      MORI_WARN(modules::METRICS, "accept() returned error: {}", std::strerror(errno));
      continue;
    }
    // Each connection on its own thread, so a slow client holds only its own
    // (for at most the request and reply deadlines), up to kMaxConnections.
    std::lock_guard<std::mutex> lk(conn_mutex_);
    for (auto it = connections_.begin(); it != connections_.end();) {
      if ((*it)->done) {
        (*it)->thread.join();
        it = connections_.erase(it);
      } else {
        ++it;
      }
    }
    if (connections_.size() >= kMaxConnections) {
      if (rejected_connections_++ % 1000 == 0) {
        MORI_WARN(modules::METRICS,
                  "{} connections already being served; closing new ones unanswered ({} so far)",
                  kMaxConnections, rejected_connections_);
      }
      ::close(client_fd);
      continue;
    }
    auto conn = std::make_unique<Connection>();
    conn->fd = client_fd;
    try {
      conn->thread = std::thread(&MetricsServer::serveConnection, this, conn.get());
    } catch (const std::system_error& e) {
      MORI_WARN(modules::METRICS, "cannot start a connection thread: {}", e.what());
      ::close(client_fd);
      continue;
    }
    connections_.push_back(std::move(conn));
  }
}

void MetricsServer::serveConnection(Connection* conn) {
  handleClient(conn->fd);
  std::lock_guard<std::mutex> lk(conn_mutex_);
  ::close(conn->fd);
  conn->fd = -1;
  conn->done = true;
}

void MetricsServer::setRouteHandler(RouteHandler handler) {
  auto next = handler ? std::make_shared<const RouteHandler>(std::move(handler)) : nullptr;
  std::lock_guard<std::mutex> lk(route_mutex_);
  route_handler_ = std::move(next);
}

std::string MetricsServer::StatusLine(int status) {
  switch (status) {
    case 200:
      return "200 OK";
    case 400:
      return "400 Bad Request";
    case 404:
      return "404 Not Found";
    case 405:
      return "405 Method Not Allowed";
    case 414:
      return "414 URI Too Long";
    case 500:
      return "500 Internal Server Error";
    case 503:
      return "503 Service Unavailable";
    default:
      MORI_WARN(modules::METRICS, "route handler returned unsupported HTTP status {}; sent 500",
                status);
      return "500 Internal Server Error";
  }
}

bool MetricsServer::handleRoute(const char* request, HttpResponse* out) {
  std::shared_ptr<const RouteHandler> handler;
  {
    std::lock_guard<std::mutex> lk(route_mutex_);
    handler = route_handler_;
  }
  if (!handler) return false;
  // Request line: METHOD SP request-target SP HTTP-version CRLF.
  const std::string_view req(request);
  const size_t line_end = req.find_first_of("\r\n");
  const std::string_view line = req.substr(0, line_end);
  const size_t sp1 = line.find(' ');
  if (sp1 == std::string_view::npos) return false;
  const size_t sp2 = line.find(' ', sp1 + 1);
  const std::string_view method = line.substr(0, sp1);
  const std::string_view target =
      line.substr(sp1 + 1, sp2 == std::string_view::npos ? std::string_view::npos : sp2 - sp1 - 1);
  if (target.empty()) return false;
  try {
    return (*handler)(method, target, out);
  } catch (const std::exception& e) {
    out->status = 500;
    out->content_type = "text/plain; charset=utf-8";
    out->body = std::string("internal error: ") + e.what() + "\n";
    return true;
  }
}

namespace {

// Each connection gets kRequestDeadline in total for its request to arrive: a
// client that sends nothing (a port probe), or a byte at a time, gives up its
// connection slot then.
constexpr std::chrono::milliseconds kRequestDeadline{3000};
// The same for the reply: a client that stops reading a large response would
// otherwise hold its slot forever once the socket buffers fill.
constexpr std::chrono::milliseconds kResponseDeadline{5000};
// Only the request line (CRLF included) is used; admin keys are
// percent-encoded into it.
constexpr size_t kMaxRequestLine = 16 * 1024;

enum class ReadResult { kLine, kTooLong, kIncomplete };

using SteadyTime = std::chrono::steady_clock::time_point;

// recv() that gives up at `deadline`: <= 0 when the peer closed, reset, or the
// deadline passed.
ssize_t RecvBefore(int fd, char* buf, size_t len, SteadyTime deadline) {
  while (true) {
    const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
        deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) return -1;
    timeval tv{static_cast<time_t>(left.count() / 1000000),
               static_cast<suseconds_t>(left.count() % 1000000)};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const ssize_t n = ::recv(fd, buf, len, 0);
    if (n < 0 && errno == EINTR) continue;
    return n;
  }
}

// Reads until the request line is complete (it may arrive in several
// segments) and leaves what was read in *request. The parsers below read it
// as a C string, so a NUL byte ends the request line early.
ReadResult ReadRequestLine(int fd, std::string* request, SteadyTime deadline) {
  char chunk[4096];
  while (true) {
    const ssize_t n = RecvBefore(fd, chunk, sizeof(chunk), deadline);
    if (n <= 0) return ReadResult::kIncomplete;
    const size_t scan_from = request->size();
    request->append(chunk, static_cast<size_t>(n));
    const size_t line_end = request->find('\n', scan_from);
    if (line_end != std::string::npos) {
      return line_end + 1 > kMaxRequestLine ? ReadResult::kTooLong : ReadResult::kLine;
    }
    if (request->size() >= kMaxRequestLine) return ReadResult::kTooLong;
  }
}

// Writes all of `data` or gives up at `deadline`. MSG_NOSIGNAL so a client
// that already went away yields EPIPE rather than a process-killing SIGPIPE.
void WriteAllBefore(int fd, const std::string& data, SteadyTime deadline) {
  size_t off = 0;
  while (off < data.size()) {
    const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
        deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) return;
    timeval tv{static_cast<time_t>(left.count() / 1000000),
               static_cast<suseconds_t>(left.count() % 1000000)};
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return;  // closed, reset, or the deadline passed
    off += static_cast<size_t>(n);
  }
}

}  // namespace

void MetricsServer::handleClient(int client_fd) {
  const SteadyTime deadline = std::chrono::steady_clock::now() + kRequestDeadline;
  std::string request;
  const ReadResult read = ReadRequestLine(client_fd, &request, deadline);
  if (read == ReadResult::kIncomplete && request.empty()) return;  // nothing asked, nothing to answer
  const char* buf = request.c_str();

  std::string body;
  std::string status;
  std::string content_type = "text/plain; version=0.0.4; charset=utf-8";
  HttpResponse route_response;

  if (read == ReadResult::kTooLong) {
    body = "Request line longer than " + std::to_string(kMaxRequestLine) + " bytes\n";
    status = "414 URI Too Long";
  } else if (read == ReadResult::kIncomplete) {
    body = "Bad Request\n";
    status = "400 Bad Request";
  } else if (std::strncmp(buf, "GET /metrics", 12) == 0) {
    // Snapshot the metric maps under mutex_ then format the body without
    // holding the lock. Lock hold time is bounded by series cardinality
    // (the map copies), not by formatted body size, so addCounter /
    // setGauge / observeAggregated callers are not blocked by the scrape.
    std::map<std::string, GaugeEntry> gauges_copy;
    std::map<std::string, CounterEntry> counters_copy;
    std::map<std::string, HistogramEntry> histograms_copy;
    std::map<std::string, LabeledGaugeFamily> labeled_gauges_copy;
    std::map<std::string, LabeledCounterFamily> labeled_counters_copy;
    std::map<std::string, LabeledHistogramFamily> labeled_histograms_copy;
    {
      std::lock_guard<std::mutex> lk(mutex_);
      gauges_copy = gauges_;
      counters_copy = counters_;
      histograms_copy = histograms_;
      labeled_gauges_copy = labeled_gauges_;
      labeled_counters_copy = labeled_counters_;
      labeled_histograms_copy = labeled_histograms_;
    }
    body = SerializeMaps(gauges_copy, counters_copy, histograms_copy, labeled_gauges_copy,
                         labeled_counters_copy, labeled_histograms_copy);
    status = "200 OK";
  } else if (handleRoute(buf, &route_response)) {
    status = StatusLine(route_response.status);
    content_type = route_response.content_type;
    body = std::move(route_response.body);
  } else if (std::strncmp(buf, "GET /", 5) == 0) {
    body = "Try GET /metrics\n";
    status = "404 Not Found";
  } else {
    body = "Bad Request\n";
    status = "400 Bad Request";
  }

  std::string response = "HTTP/1.1 " + status +
                         "\r\n"
                         "Content-Type: " +
                         content_type +
                         "\r\n"
                         "Content-Length: " +
                         std::to_string(body.size()) +
                         "\r\n"
                         "Connection: close\r\n"
                         "\r\n" +
                         body;

  WriteAllBefore(client_fd, response, std::chrono::steady_clock::now() + kResponseDeadline);
  if (read == ReadResult::kTooLong) {
    // Closing with unread input sends a reset, which can discard the reply
    // before the client reads it; consume the rest, within the same deadline
    // and at most 1 MiB.
    ::shutdown(client_fd, SHUT_WR);
    char sink[4096];
    size_t drained = 0;
    ssize_t n;
    while (drained < (1u << 20) && (n = RecvBefore(client_fd, sink, sizeof(sink), deadline)) > 0) {
      drained += static_cast<size_t>(n);
    }
  }
}

}  // namespace metrics
}  // namespace mori
