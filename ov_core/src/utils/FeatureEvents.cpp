#include "FeatureEvents.h"

#include <boost/filesystem.hpp>
#include <cstdio>

#include "colors.h"
#include "print.h"

using namespace ov_core;

namespace {
std::string num(double x) {
  if (std::isnan(x))
    return "";
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.6g", x);
  return buf;
}
std::string tstr(double t) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.6f", t);
  return buf;
}
} // namespace

FeatureEvents &FeatureEvents::get() {
  static FeatureEvents instance;
  return instance;
}

void FeatureEvents::open(const std::string &dir) {
  std::lock_guard<std::mutex> lck(_mtx);
  if (_enabled)
    return;
  boost::filesystem::create_directories(dir);
  _dir = dir;
  _ev.open(dir + "/feature_events.csv");
  _frames.open(dir + "/label_frames.csv");
  if (!_ev.is_open() || !_frames.is_open()) {
    PRINT_ERROR(RED "[FEATURE-EVENTS]: cannot write into %s, logging disabled\n" RESET, dir.c_str());
    return;
  }
  _ev << "t,feat_id,cam,stage,reason,cls_px,boundary,cls_major,age,n_obs,u,v,chi2,chi2_thr,dof,dpos,dori,dyaw,info,value\n";
  _frames << "t,cam,has_mask\n";
  _enabled = true;
  PRINT_INFO("[FEATURE-EVENTS]: logging feature decisions into %s\n", dir.c_str());
}

void FeatureEvents::close() {
  std::lock_guard<std::mutex> lck(_mtx);
  if (!_enabled)
    return;
  _enabled = false;
  _ev.close();
  _frames.close();
  write_summary();
}

void FeatureEvents::write_summary() {
  // caller holds _mtx; written to a temporary file and renamed, so a killed node leaves a complete summary
  std::string tmp = _dir + "/feature_summary.csv.tmp";
  std::ofstream sum(tmp);
  sum << "feat_id,cam_birth,cams,t_birth,t_last,lifetime,n_obs,cls_birth,cls_major,frac_major,n_boundary,track_end,fate,"
         "n_msckf_accept,n_msckf_reject,n_slam_update,n_slam_reject,slam,cls_hist\n";
  std::map<size_t, const Record *> sorted;
  for (const auto &r : _recs)
    sorted[r.first] = &r.second;
  for (const auto &p : sorted) {
    const Record &r = *p.second;
    int maj = major_class(r);
    double frac = (r.n_obs > 0 && maj >= -1 && r.cls_count.count(maj)) ? (double)r.cls_count.at(maj) / r.n_obs : NAN;
    std::string cams;
    for (int c = 0; c < 32; c++)
      if (r.cams & (1u << c))
        cams += (cams.empty() ? "" : "|") + std::to_string(c);
    sum << p.first << "," << r.cam_birth << "," << cams << "," << tstr(r.t_birth) << "," << tstr(r.t_last) << ","
        << num(r.t_last - r.t_birth) << "," << r.n_obs << "," << r.cls_birth << "," << maj << "," << num(frac) << "," << r.n_boundary
        << "," << r.track_end << "," << r.fate << "," << r.n_msckf_accept << "," << r.n_msckf_reject << "," << r.n_slam_update << ","
        << r.n_slam_reject << "," << (int)r.slam << ",";
    bool first = true; // observations per class, "class:count|class:count"
    for (const auto &c : r.cls_count) {
      sum << (first ? "" : "|") << c.first << ":" << c.second;
      first = false;
    }
    sum << "\n";
  }
  sum.close();
  std::rename(tmp.c_str(), (_dir + "/feature_summary.csv").c_str());
}

void FeatureEvents::set_labels(size_t cam, double t, const cv::Mat &labels) {
  if (!_enabled)
    return;
  std::lock_guard<std::mutex> lck(_mtx);
  if (!_enabled) // closed while waiting
    return;
  auto &q = _labels[cam];
  q.emplace_back(t, labels);
  while (q.size() > 4) // current + previous frames: detection and KLT failures refer to the previous image
    q.pop_front();
  _frames << tstr(t) << "," << cam << "," << (int)!labels.empty() << "\n";
  // periodic summary (every 5 s of data): the node is often killed at shutdown before close() runs
  if (std::isnan(_t_summary) || t - _t_summary > 5.0) {
    _t_summary = t;
    _ev.flush();
    _frames.flush();
    write_summary();
  }
}

FeatureEvents::Label FeatureEvents::lookup(size_t cam, double t, float u, float v) {
  Label l;
  if (std::isnan(u) || std::isnan(v) || _labels.find(cam) == _labels.end())
    return l;
  const cv::Mat *m = nullptr;
  for (const auto &p : _labels.at(cam))
    if (std::abs(p.first - t) < 1e-4)
      m = &p.second;
  if (m == nullptr || m->empty())
    return l;
  int x = (int)std::lround(u), y = (int)std::lround(v);
  if (x < 0 || y < 0 || x >= m->cols || y >= m->rows)
    return l;
  l.cls = m->at<uint8_t>(y, x);
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
      int xx = std::min(std::max(x + dx, 0), m->cols - 1), yy = std::min(std::max(y + dy, 0), m->rows - 1);
      if (m->at<uint8_t>(yy, xx) != l.cls)
        l.boundary = 1;
    }
  return l;
}

int FeatureEvents::major_class(const Record &r) const {
  int best = -1, n = -1;
  for (const auto &c : r.cls_count)
    if (c.second > n) {
      best = c.first;
      n = c.second;
    }
  return best;
}

void FeatureEvents::observe(size_t featid, size_t cam, double t, float u, float v) {
  if (!_enabled)
    return;
  std::lock_guard<std::mutex> lck(_mtx);
  if (!_enabled) // closed while waiting
    return;
  Label l = lookup(cam, t, u, v);
  Record &r = _recs[featid];
  if (r.n_obs == 0) {
    r.t_birth = t;
    r.cam_birth = (int)cam;
    r.cls_birth = l.cls;
  }
  r.t_last = std::isnan(r.t_last) ? t : std::max(r.t_last, t);
  r.cams |= (1u << cam);
  r.n_obs++;
  r.n_boundary += l.boundary;
  r.cls_count[l.cls]++;
}

void FeatureEvents::event(double t, size_t featid, int cam, const std::string &stage, const std::string &reason, float u, float v,
                          const Values &vals, double t_px) {
  if (!_enabled)
    return;
  std::lock_guard<std::mutex> lck(_mtx);
  if (!_enabled) // closed while waiting
    return;
  Label l = (cam >= 0) ? lookup((size_t)cam, t_px < 0 ? t : t_px, u, v) : Label();
  int maj = -1, n_obs = 0;
  double age = NAN;
  auto it = _recs.find(featid);
  if (stage != "update_total") {
    Record &r = _recs[featid];
    if (stage == "detect") {
      // birth class is taken from the first database observation; keep the detection pixel if nothing else is known
      if (r.n_obs == 0 && r.cls_birth < 0)
        r.cls_birth = l.cls;
    } else if (stage == "track_end") {
      r.track_end = reason;
    } else {
      r.fate = stage + ":" + reason;
      if (stage == "msckf")
        (reason == "accept" ? r.n_msckf_accept : r.n_msckf_reject)++;
      if (stage == "slam_update")
        (reason == "accept" ? r.n_slam_update : r.n_slam_reject)++;
      if (stage == "slam_init" && reason == "accept")
        r.slam = true;
    }
    it = _recs.find(featid);
  }
  if (it != _recs.end()) {
    maj = major_class(it->second);
    n_obs = it->second.n_obs;
    if (!std::isnan(it->second.t_birth))
      age = t - it->second.t_birth;
  }
  _ev << tstr(t) << "," << featid << "," << cam << "," << stage << "," << reason << "," << l.cls << "," << l.boundary << "," << maj << ","
      << num(age) << "," << n_obs << "," << num(u) << "," << num(v) << "," << num(vals.chi2) << "," << num(vals.chi2_thr) << ","
      << num(vals.dof) << "," << num(vals.dpos) << "," << num(vals.dori) << "," << num(vals.dyaw) << "," << num(vals.info) << ","
      << num(vals.value) << "\n";
}
