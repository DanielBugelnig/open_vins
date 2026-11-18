/*
 * OASIS feature life-cycle logger (OpenVINS instrumentation, logging only: the estimator behaves the same with it on or off).
 *
 * Records every decision OpenVINS takes about a visual feature together with the semantic class of the pixel it sits on
 * (segmentation masks streamed next to the images). Enabled by `record_feature_events: true`; writes into
 * `feature_events_dir`:
 *   feature_events.csv   one row per decision (frontend pruning / KLT / RANSAC, scheduling, triangulation, chi2 gates,
 *                        accepted updates with their exact per-feature state correction, SLAM init / marginalisation)
 *   feature_summary.csv  one row per feature track id at shutdown (birth, lifetime, classes, how the track ended, how it was used)
 *   label_frames.csv     per camera frame: whether a segmentation mask was available
 * Column meanings: docs/openvins/FEATURE_EVENTS.md (OASIS repository).
 */

#ifndef OV_CORE_FEATURE_EVENTS_H
#define OV_CORE_FEATURE_EVENTS_H

#include <cmath>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

#include <opencv2/opencv.hpp>

namespace ov_core {

/// Extra numbers attached to a feature event (NaN = not applicable)
struct FeatureEventValues {
  double chi2 = NAN, chi2_thr = NAN, dof = NAN;
  double dpos = NAN, dori = NAN, dyaw = NAN, info = NAN;
  double value = NAN;
};

class FeatureEvents {
public:
  typedef FeatureEventValues Values;

  static FeatureEvents &get();

  /// Start logging into this directory (created if missing)
  void open(const std::string &dir);
  void close();
  bool enabled() const { return _enabled; }

  /// Segmentation (class id, mono8) of camera cam at image time t; an empty Mat marks a frame without mask
  void set_labels(size_t cam, double t, const cv::Mat &labels);

  /// A new observation of track featid entered the feature database
  void observe(size_t featid, size_t cam, double t, float u, float v);

  /// Log a decision. If u/v are given, the pixel label at (cam, t_px) is looked up (t_px < 0: use t).
  void event(double t, size_t featid, int cam, const std::string &stage, const std::string &reason, float u = NAN, float v = NAN,
             const FeatureEventValues &vals = FeatureEventValues(), double t_px = -1.0);

  /// Reason of the last failed FeatureInitializer call (set there, read by the updaters; backend is single-threaded)
  void set_fail_reason(const std::string &r) { _fail_reason = r; }
  std::string fail_reason() const { return _fail_reason; }

  /// Last chi2 test of StateHelper::initialize (SLAM delayed init)
  void set_last_chi2(double chi2, double thr, double dof) {
    _last.chi2 = chi2;
    _last.chi2_thr = thr;
    _last.dof = dof;
  }
  Values last_chi2() const { return _last; }

  ~FeatureEvents() { close(); }

private:
  FeatureEvents() = default;

  struct Label {
    int cls = -1;     // class id, -1 = no mask
    int boundary = 0; // 1 if the 3x3 neighbourhood holds more than one class
  };
  Label lookup(size_t cam, double t, float u, float v);

  struct Record {
    double t_birth = NAN, t_last = NAN;
    int cam_birth = -1, cls_birth = -1;
    unsigned cams = 0; // bit mask of cameras
    int n_obs = 0, n_boundary = 0;
    std::map<int, int> cls_count;
    std::string track_end = "alive"; // how the image track ended
    std::string fate = "none";       // last backend decision
    int n_msckf_accept = 0, n_msckf_reject = 0, n_slam_update = 0, n_slam_reject = 0;
    bool slam = false;
  };
  int major_class(const Record &r) const;
  void write_summary(); // needs _mtx held
  double _t_summary = NAN;

  bool _enabled = false;
  std::mutex _mtx;
  std::ofstream _ev, _frames;
  std::string _dir;
  std::map<size_t, std::deque<std::pair<double, cv::Mat>>> _labels;
  std::unordered_map<size_t, Record> _recs;
  std::string _fail_reason;
  Values _last;
};

} // namespace ov_core

#endif // OV_CORE_FEATURE_EVENTS_H
