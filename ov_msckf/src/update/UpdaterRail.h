/*
 * OASIS: rail updates for OpenVINS (heating pipes of a greenhouse seen by a camera).
 */

#ifndef OV_MSCKF_UPDATER_RAIL_H
#define OV_MSCKF_UPDATER_RAIL_H

#include <Eigen/Eigen>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ov_type {
class Vec;
} // namespace ov_type

namespace ov_msckf {

class State;

/**
 * @brief OASIS: EKF update with the heating-pipe rails seen by one camera, Model A (rail direction).
 *
 * Reads the plane normals of the pipe axes per image from a measurement file (rows with edge == axis of
 * scripts/rail_tracking/rail_measurements.py: t_ns, pipe, n in the camera frame and its 3x3 covariance). Each pipe
 * axis lies in its plane, so for the true state
 *
 *     h = n^T R_ItoC R_GtoI d(phi) = 0,   d(phi) = [cos phi, sin phi, 0]^T,
 *
 * with R_GtoI the orientation of the newest clone and phi the rail direction in the VIO world frame (a new state, no
 * process noise). The residual is -h, the Jacobians are
 *
 *     H_theta = n^T R_ItoC [R_GtoI d]_x   (clone orientation, JPL error),   H_phi = n^T R_ItoC R_GtoI [-sin phi, cos phi, 0]^T,
 *
 * and the noise is d_C^T Cov(n) d_C + sigma_m^2 (d_C the predicted rail direction in the camera frame). A global yaw
 * changes yaw and phi together and leaves h unchanged: H_theta R_GtoI e_z + H_phi = 0 (logged as "gauge").
 *
 * phi is initialised from the first frame with two pipes whose directions agree (d_C ~ n x up_C), with
 * StateHelper::initialize, so its cross-covariance with the pose is correct. No triangulation, no nullspace
 * projection: every image is compared with the current clone. All pipes of an image share one chi2 test (m dof),
 * so either all of them update the state or none (a test per pipe pushed tilt errors into heading).
 */
class UpdaterRail {

public:
  struct Options {
    std::string meas_file;                         ///< rail measurement CSV
    std::string log_file;                          ///< per-row log CSV (empty: no log)
    double sigma_m = 0.02 * M_PI / 180.0;          ///< model / calibration error added to every row [rad]
    double chi2_multiplier = 1.0;                  ///< on the 95 % chi2 threshold
    int cam_id = 0;                                ///< camera whose images the rows belong to (its extrinsics)
    double init_max_disagreement = 2.0 * M_PI / 180.0; ///< max direction difference of the two pipes at init [rad]
  };

  explicit UpdaterRail(const Options &options);
  ~UpdaterRail();

  /// Rows loaded?
  bool ok() const { return !_rows.empty(); }

  /**
   * @brief Update with the rail rows of the image at timestamp (the key of the newest clone).
   * @return true if the state changed (then the propagator cache must be invalidated)
   */
  bool update(std::shared_ptr<State> state, double timestamp);

private:
  struct Row {
    std::string pipe;
    Eigen::Vector3d n;
    Eigen::Matrix3d C;
  };

  bool try_initialize(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows);

  void log(const std::shared_ptr<State> &state, double t, const char *what, const std::string &pipe, double res, double sigma,
           double chi2, double thr, int accepted, double gauge);

  Options _opt;
  std::map<long long, std::vector<Row>> _rows; ///< by image stamp [ns]
  std::shared_ptr<ov_type::Vec> _phi;          ///< rail direction in the VIO world frame, null until initialised
  std::ofstream _log;
  size_t _frames = 0, _rows_seen = 0, _rows_accepted = 0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_RAIL_H
