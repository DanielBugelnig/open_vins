/*
 * OASIS: rail updates for OpenVINS (heating pipes of a greenhouse seen by a camera).
 */

#ifndef OV_MSCKF_UPDATER_RAIL_H
#define OV_MSCKF_UPDATER_RAIL_H

#include <Eigen/Eigen>
#include <cmath>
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
 *
 * Re-initialisation (reinit_after > 0): a rejection streak this long [s] removes phi (a state is marginalised, a
 * fixed phi dropped); the next image with two pipes initialises it again at the current heading. Images without
 * rail rows do not count. The log gets a row what = reinit, its column accepted holds the streak length.
 * Initialisation (also after a re-init): init_min_points waits for an image whose pipes all have that many edge
 * points (column N), i.e. long pipe pieces that fix the tilt across the rail well; init_check false applies the
 * initialisation without its chi2 test, so it also corrects a tilt error the filter takes for impossible.
 *
 * Fixed rail direction (fix_after > 0). The rail lies still in the world, so the true phi is constant. With phi in the
 * state the filter, which takes its heading for known better than it is (unmodelled gyro misalignment and scale),
 * put the heading drift into phi: phi followed the drift (0.1-0.36 deg in 30 s) and the heading was not corrected.
 * fix_after [s] after the initialisation, once fix_min_accepted images were accepted, phi is conditioned on its
 * estimate (an update phi = phi_hat with residual 0 and a vanishing noise: the state does not move, the heading
 * variance falls to that of heading - phi and the cross-covariances follow) and marginalised. From then on phi is a
 * constant of the model, H has no phi column, and every rail correction goes into the attitude: the rails observe
 * the absolute heading, also across (parallel) rows; a re-init after a rejection streak starts phi as a state again.
 *
 * Log column yaw_off_deg: the heading offset that explains the image's residuals alone, h^T S^-1 r / h^T S^-1 h
 * (h = H_theta R_GtoI e_z, the heading column), a diagnostic.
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
    double reinit_after = 0.0;                     ///< rejection streak [s] after which phi is re-initialised, 0: off
    int init_min_points = 0;                       ///< initialise only on images whose pipes all have this many edge points (N), 0: off
    bool init_check = true;                        ///< chi2 test of the initialisation (false: always applied)
    double fix_after = 0.0;                        ///< fix phi this long [s] after its initialisation, 0: never
    int fix_min_accepted = 15;                     ///< and only after this many accepted images since the initialisation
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
    int N = 0; ///< edge points of the pipe (both edges)
  };

  bool try_initialize(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows);

  /// remove phi from the state (marginalise), so the next image initialises it again
  void reset_phi(std::shared_ptr<State> state, double timestamp, const char *what);

  /// one rejected image: re-initialisation by the length of the streak
  bool on_reject(std::shared_ptr<State> state, double timestamp);

  /// condition on phi = phi_hat (update with residual 0) and marginalise it: phi becomes a constant
  void fix_phi(std::shared_ptr<State> state, double timestamp);

  void log(const std::shared_ptr<State> &state, double t, const char *what, const std::string &pipe, double res, double sigma,
           double chi2, double thr, int accepted, double gauge, double yaw_off = NAN);

  Options _opt;
  std::map<long long, std::vector<Row>> _rows; ///< by image stamp [ns]
  std::shared_ptr<ov_type::Vec> _phi;          ///< rail direction in the VIO world frame, null until initialised
  std::ofstream _log;
  size_t _frames = 0, _rows_seen = 0, _rows_accepted = 0;
  size_t _n_reinit = 0;
  int _streak = 0;                  ///< rejected images in a row (phi initialised)
  double _streak_t0 = -1.0;         ///< stamp of the first image of the streak
  bool _fixed = false;              ///< phi fixed: a constant (_phi_fixed), no longer in the state
  double _phi_fixed = 0.0;          ///< the fixed rail direction [rad]
  double _init_t = -1.0;            ///< stamp of the last initialisation
  int _acc_since_init = 0;          ///< accepted images since the last initialisation
  size_t _n_fix = 0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_RAIL_H
