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
 * Direct initialisation (init_direct, no state). phi is the mean of the pipe directions n x up_C of the first
 * init_frames images that pass the initialisation checks (two pipes that agree, init_min_points), computed with the
 * current attitude, and is a constant from then on: never a state, so no conditioning, marginalisation or gauge
 * question. Its error only shifts the (unobservable) heading reference. The image that completes it is updated
 * at once, without the chi2 test if init_check is false, which corrects the tilt across the rail.
 *
 * Model B (model_b, needs init_direct): the plane of a pipe also contains its axis, a line at the lateral offset
 * c_k and the height z of the pair in the VIO world: q = c_k p(phi) + z e_z + t d(phi), p = e_z x d. Each pipe gives a
 * second row, the angle of the axis point closest to the camera out of the plane,
 *
 *     r = -n^T u,  u = q_C / |q_C|,  q_C = R_ItoC R_GtoI (q - p_IinG) + p_IinC,
 *     H_theta = n^T R_ItoC [R_GtoI (q - p_IinG)]_x / |q_C|,   H_p = -n^T R_ItoC R_GtoI / |q_C|,
 *
 * noise u^T Cov(n) u + sigma_m^2, correlated with the direction row of the pipe by d_C^T Cov(n) u. It observes the
 * height and the lateral position against the rails, and the roll about the rail; the position along the rail stays
 * unobserved. c_k and z are constants too, set in stages after phi: once init_frames images were accepted with phi
 * (tilt corrected), the next init_frames images with both pipes of the pair give c and z by least squares from
 * n_G^T (c_k p + z e_z - p_CinG) = 0, c_k = c +- pipe_spacing / 2 (the side assignment whose rails lie below the
 * camera). Pipes of another pair (another row) keep only their direction row. Log rows init (phi) and init_pos
 * (res_deg = c [m], sigma_deg = z [m]); point rows carry the pipe name with "@p".
 * Honest weighting of the point rows: pos_sigma [m] is the deviation of the real rails from the constant c, z
 * (sag, floor, spacing tolerance), added to R as (pos_sigma / |q_C|)^2 (upper bound: the full deviation normal to the
 * edge plane). Such errors persist over metres, so pos_min_dist [m] adds point rows only after the camera has moved
 * that far since the last accepted point rows (decimation: the filter cannot average a persistent error away);
 * direction rows stay in every image. 0: off (every image, fit noise only).
 * Direction rows: sigma_m [rad] (rail rotation against the camera: calibration, slope) is added to R of every row,
 * the point rows included. dir_min_dist [m] decimates the direction rows the same way, but only once the
 * initialisation is complete (phi fixed, init_frames accepted images, Model B: c, z set); images whose rows are all
 * decimated make no update. sigma_m and pos_sigma are treated as uncorrelated (between rows, pipes and images).
 *
 * Schmidt phi alone (phi a consider state without the rail bias) was tried on 2026-12-10 and removed: the direction
 * rows fix heading - phi as if exact, so a phi error only moves heading and phi together (A14 s101, no effect).
 *
 * Schmidt rail bias (bias_schmidt_sigma > 0). The measured normals are rotated against the camera by a constant
 * delta (camera extrinsic error, rail slope): n_meas = Exp(delta) n. With the true normal n = n_meas - delta x n_meas,
 * h = n^T v - delta^T (n x v), so H_delta = -(n x v)^T, with v = d_C for direction rows and u for point rows.
 * delta (3, camera frame) enters the state at the direct initialisation as a Schmidt variable: value 0, covariance
 * sigma^2 I, no cross-covariance, never corrected. Every rail row then knows all rows share the same rotation, so
 * neither many images (no averaging away) nor the line of the point rows can force a turned heading or track on VIO.
 * Alone it barely helps against the sideways drift (A14 s101: 15.1 -> 14.4 cm): phi is still exact, so the line keeps
 * its direction; a rotation of the measurement only shifts the lateral offset by about h delta. With both, phi is
 * initialised after delta with the pseudo-measurement phi - e_z,I^T theta + g^T delta = const (g = d phi_img / d delta
 * of the completing image, numerically): phi carries the same rail bias, so line, direction rows and heading can turn
 * together within sigma and the VIO velocity decides the direction along the rails. phi_schmidt_sigma is then only
 * the independent part (init noise of the 10-image mean); it is ignored without bias_schmidt_sigma. Point rows get
 * H_phi = -(H_p p) s, s = d^T (p_C - a) the distance along the rails from the point a where c, z were fitted.
 * The first version had the sign of g^T delta wrong (phi and the bias anti-correlated); its runs of 2026-12-10
 * (pm_benchmark_rails_sigm *pbsch*, pm_benchmark_rails_cal railBpb*) let the heading drift and are invalid.
 *
 * Rail line as states (line_state 1: Schmidt, 2: estimated; 2026-12-10). phi, c and z are found from the pose at
 * the initialisation, so their errors are that pose's errors: as constants the filter takes its heading and lateral
 * position at that moment for exact (Model B: NEES of heading 1e3-1e4, of position 1e2 on matched data). With
 * line_state > 0 phi enters with the pseudo-measurement above (heading, and the rail bias if on), and c, z of Model B
 * with c = p^T (q - a_h), z = e_z^T q of the axis point q near the camera, q_true - q_hat = dp_I + dtheta_G x (q - p_I)
 * (+ [q - p_C]_x R_CtoG delta), plus line_init_sigma. The line is given relative to the anchor a (camera position at
 * the fit), so a heading error turns phi alone and c follows the position. Point rows get H_c = H_q p, H_z = H_q e_z,
 * H_phi = H_q dq/dphi (H_q = -H_p). The prediction uses the state's phi, c, z (the vision updates move them through
 * the cross-covariance, also as Schmidt states). line_state 2 corrects them with every rail row.
 * The same holds for the rail bias: every rail row uses n_meas - b_hat x n_meas (the vision updates move b_hat).
 * Before this the Schmidt phi predicted with the initial phi although the vision updates had moved the state's phi
 * (0.13 deg on s103), the rows ignored b_hat (chi2 / dof 2-7 at large b_y), and the point rows turned the line about
 * the anchor in H but about the world origin in q.
 *
 * Outlier test: chi2_gate false uses every image (the chi2 is only logged); with an overconfident filter (IMU errors
 * the model lacks) the test rejects good images once the constants phi, c, z make the rails an absolute reference.
 * min_points leaves out rows with few edge points (column N).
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
    bool init_direct = false;                      ///< phi (and c, z) as constants from the first images, never a state
    int init_frames = 10;                          ///< images averaged for the direct initialisation
    bool model_b = false;                          ///< Model B: also the plane through the pipe axis (position)
    double pipe_spacing = 0.55;                    ///< distance between the two pipe axes of a pair [m]
    bool chi2_gate = true;                         ///< chi2 test per image (false: every image is used, chi2 only logged)
    int min_points = 0;                            ///< rows with fewer edge points (column N) are not used
    double pos_sigma = 0.0;                        ///< Model B: rail geometry deviation in R of the point rows [m]
    double pos_min_dist = 0.0;                     ///< Model B: camera travel between point-row updates [m], 0: every image
    double dir_min_dist = 0.0;                     ///< camera travel between direction-row updates [m] after the init, 0: every image
    double phi_schmidt_sigma = 0.0;                ///< direct init, with bias_schmidt_sigma: phi a Schmidt state correlated with the rail bias, own std [rad]
    double bias_schmidt_sigma = 0.0;               ///< rotation of the rail measurements against the camera, 3-axis Schmidt state, prior std per axis [rad]
    int line_state = 0;                            ///< direct init: phi (Model B: c, z) 0 constants, 1 Schmidt states, 2 estimated states
    double line_init_sigma = 0.005;                ///< line_state > 0: init noise of c, z beyond the pose coupling [m]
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

  /// direct initialisation: collect phi from the image; true once phi is set (the image is then used for an update)
  bool init_direct(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows);

  /// Model B: collect the image for the lateral offset and height of the pair; sets them after init_frames images
  void init_position(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows);

  /// phi of each pipe from its plane and gravity (n x up_C) with the current attitude; empty if the image fails
  /// the initialisation checks (two pipes, agreement, edge points, plane not horizontal)
  std::vector<double> pipe_directions(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows);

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
  std::vector<double> _init_phis;   ///< direct initialisation: phi of the images collected so far
  bool _force_update = false;       ///< update the next image without the chi2 test (direct init, init_check false)
  // Model B
  std::string _pos_names[2];        ///< the two pipes of the pair being initialised
  Eigen::Matrix2d _pos_A[2];        ///< normal equations of c, z for both side assignments
  Eigen::Vector2d _pos_b[2];
  int _pos_n = 0;                   ///< images collected
  double _pos_cam_z = 0.0;          ///< sum of the camera heights of those images
  std::map<std::string, double> _half;   ///< offset of each pipe axis from the pair centre, +- pipe_spacing / 2 [m]
  double _c_rail = 0.0;             ///< lateral offset of the pair centre from the anchor (constant; line_state 0) [m]
  double _z_rail = 0.0;             ///< height of the pipe axes (constant; line_state 0) [m]
  std::shared_ptr<ov_type::Vec> _line; ///< line_state > 0: (c, z) as a state, null otherwise
  bool _have_last_pos = false;      ///< a point-row update happened since the position init
  Eigen::Vector3d _last_pos_p;      ///< camera position at that update (decimation, pos_min_dist)
  size_t _n_pos_updates = 0;        ///< images whose point rows were used
  bool _have_last_dir = false;      ///< a direction-row update happened since the initialisation (decimation)
  Eigen::Vector3d _last_dir_p;      ///< camera position at that update (dir_min_dist)
  size_t _n_dir_updates = 0;        ///< images whose direction rows were used after the initialisation
  bool _schmidt = false;            ///< phi is a Schmidt state (never corrected by rail rows)
  bool _phi_state = false;          ///< phi is a state after the direct initialisation (Schmidt or estimated)
  Eigen::Vector3d _anchor;          ///< Model B: camera position where c, z were fitted (origin of c, pivot of a phi error)
  std::shared_ptr<ov_type::Vec> _bias; ///< rotation of the rail measurements against the camera (Schmidt state), null if off
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_RAIL_H
