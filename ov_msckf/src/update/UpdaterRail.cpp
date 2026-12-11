/*
 * OASIS: rail updates for OpenVINS (heating pipes of a greenhouse seen by a camera).
 */

#include "UpdaterRail.h"

#include "state/State.h"
#include "state/StateHelper.h"
#include "types/PoseJPL.h"
#include "types/Vec.h"
#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"

#include <boost/math/distributions/chi_squared.hpp>
#include <cmath>
#include <limits>
#include <sstream>

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {

Eigen::Vector3d rail_dir(double phi) { return Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.0); }
Eigen::Vector3d rail_perp(double phi) { return Eigen::Vector3d(-std::sin(phi), std::cos(phi), 0.0); }

double chi2_95(int dof) {
  boost::math::chi_squared dist(dof);
  return boost::math::quantile(dist, 0.95);
}

std::vector<std::string> split(const std::string &line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ','))
    out.push_back(cell);
  if (!line.empty() && line.back() == ',')
    out.emplace_back();
  return out;
}

/// a rail direction difference wrapped to [-pi/2, pi/2) (a rail has no orientation)
double wrap_half(double a) { return a - M_PI * std::floor(a / M_PI + 0.5); }

/// angle between two rail directions, modulo pi (a rail has no orientation), a, b in rad
double dir_diff(double a, double b) {
  double d = std::fmod(std::fabs(a - b), M_PI);
  return std::min(d, M_PI - d);
}

/// init noise of phi (10-image mean) when phi_schmidt_sigma is not given [rad]
constexpr double kPhiInitSigma = 0.02 * M_PI / 180.0;

} // namespace

//constructor
UpdaterRail::UpdaterRail(const Options &options) : _opt(options) {
  std::ifstream f(_opt.meas_file);
  if (!f) {
    PRINT_ERROR(RED "[RAIL]: cannot read the measurement file '%s', rail updates are off\n" RESET, _opt.meas_file.c_str());
    return;
  }
  std::string line;
  std::getline(f, line);
  std::vector<std::string> head = split(line); //splitting by comma
  auto col = [&](const std::string &name) { //lambda function
    for (size_t i = 0; i < head.size(); i++)
      if (head[i] == name)
        return (int)i; //returns col with index of the column called name
    return -1;
  };
  //getting indices
  const int it = col("t_ns"), ip = col("pipe"), ie = col("edge"); //it stamp, ip, pipe, ie edge type
  const int in[3] = {col("nx"), col("ny"), col("nz")}; //normal
  const int ic[6] = {col("c_xx"), col("c_xy"), col("c_xz"), col("c_yy"), col("c_yz"), col("c_zz")}; //covariance
  const int iN = col("N"); // edge points of both edges (axis rows), optional
  if (iN < 0 && _opt.init_min_points > 0) {
    PRINT_WARNING(YELLOW "[RAIL]: '%s' has no column N, the minimum of edge points for the initialisation is off\n" RESET,
                  _opt.meas_file.c_str());
    _opt.init_min_points = 0;
  }
  // consistency check
  for (int c : {it, ip, ie, in[0], in[1], in[2], ic[0], ic[1], ic[2], ic[3], ic[4], ic[5]}) {
    if (c < 0) {
      PRINT_ERROR(RED "[RAIL]: '%s' lacks a column (t_ns, pipe, edge, nx..nz, c_xx..c_zz), rail updates are off\n" RESET,
                  _opt.meas_file.c_str());
      return;
    }
  }
  size_t n = 0;
  while (std::getline(f, line)) {
    std::vector<std::string> v = split(line); //extracting row by row
    if ((int)v.size() < (int)head.size() || v.at(ie) != "axis") //now only the axis is taken (computed by the inner and outer edge)
      continue;
    Row r;
    r.pipe = v.at(ip);
    r.n << std::stod(v.at(in[0])), std::stod(v.at(in[1])), std::stod(v.at(in[2])); //normal (string to double) 
    double xx = std::stod(v.at(ic[0])), xy = std::stod(v.at(ic[1])), xz = std::stod(v.at(ic[2]));
    double yy = std::stod(v.at(ic[3])), yz = std::stod(v.at(ic[4])), zz = std::stod(v.at(ic[5]));
    r.C << xx, xy, xz, xy, yy, yz, xz, yz, zz; //cov
    r.N = iN >= 0 && !v.at(iN).empty() ? std::stoi(v.at(iN)) : 0;
    _rows[std::stoll(v.at(it))].push_back(r); //push into row map, timestamp (string to longlong)
    n++;
  }
  //Log
  PRINT_INFO(GREEN "[RAIL]: model A, %zu axis rows in %zu images from %s (sigma_m %.3f deg, chi2 x%.1f, cam%d)\n" RESET, n,_rows.size(), _opt.meas_file.c_str(), _opt.sigma_m * 180.0 / M_PI, _opt.chi2_multiplier, _opt.cam_id);
  PRINT_INFO(GREEN "[RAIL]: re-init after %.2f s of rejections (0: off)\n" RESET, _opt.reinit_after);
  PRINT_INFO(GREEN "[RAIL]: initialisation: at least %d edge points per pipe, chi2 test %s\n" RESET, _opt.init_min_points,
             _opt.init_check ? "on" : "off");
  PRINT_INFO(GREEN "[RAIL]: chi2 gate %s, rows need >= %d edge points\n" RESET, _opt.chi2_gate ? "on" : "off (logged only)",
             _opt.min_points);
  if (_opt.init_direct) {
    PRINT_INFO(GREEN "[RAIL]: model %s, phi%s constant from the mean of %d images (direct initialisation, never a state), "
                     "pipe spacing %.3f m (model B)\n" RESET,
               _opt.model_b ? "B" : "A", _opt.model_b ? ", c, z" : "", _opt.init_frames, _opt.pipe_spacing);
    if (_opt.model_b) {
      PRINT_INFO(GREEN "[RAIL]: model B point rows: rail geometry sigma %.3f m in R, every %.2f m of travel (0: every image)\n" RESET,
                 _opt.pos_sigma, _opt.pos_min_dist);
    }
    PRINT_INFO(GREEN "[RAIL]: direction rows: sigma_m %.3f deg, every %.2f m of travel after the initialisation (0: every image)\n" RESET,
               _opt.sigma_m * 180.0 / M_PI, _opt.dir_min_dist);
    if (_opt.line_state > 0) {
      PRINT_INFO(GREEN "[RAIL]: rail line phi%s %s, correlated with the pose at the initialisation (init std phi %.3f deg, "
                       "c, z %.3f m)\n" RESET, _opt.model_b ? ", c, z" : "",
                 _opt.line_state == 1 ? "Schmidt (consider) states" : "estimated states",
                 (_opt.phi_schmidt_sigma > 0.0 ? _opt.phi_schmidt_sigma : kPhiInitSigma) * 180.0 / M_PI, _opt.line_init_sigma);
    } else {
      PRINT_INFO(GREEN "[RAIL]: phi %s\n" RESET, (_opt.phi_schmidt_sigma > 0.0 && _opt.bias_schmidt_sigma > 0.0)
                                                      ? "a Schmidt (consider) state, correlated with the rail bias"
                                                      : "an exact constant");
    }
    if (_opt.line_state == 0 && _opt.phi_schmidt_sigma > 0.0 && _opt.bias_schmidt_sigma <= 0.0)
      PRINT_WARNING(YELLOW "[RAIL]: rail_phi_schmidt_sigma_deg needs rail_bias_schmidt_sigma_deg > 0: phi stays a constant\n" RESET);
  } else {
    PRINT_INFO(GREEN "[RAIL]: phi fixed %.2f s after the initialisation (>= %d accepted images, 0 s: never)\n" RESET,
               _opt.fix_after, _opt.fix_min_accepted);
  }
  if (!_opt.log_file.empty()) {
    _log.open(_opt.log_file, std::ofstream::out | std::ofstream::trunc);
    if (_log)
      _log << "t,what,pipe,res_deg,sigma_deg,chi2,chi2_thr,accepted,phi_deg,phi_std_deg,gauge,yaw_off_deg,c_m,z_m,anchor_x,anchor_y\n";
    else
      PRINT_WARNING(YELLOW "[RAIL]: cannot write the log '%s'\n" RESET, _opt.log_file.c_str());
  }
}
// destructor
UpdaterRail::~UpdaterRail() {
  PRINT_INFO("[RAIL]: %zu images with rail rows, %zu rows, %zu accepted, phi %s, %zu fixes, %zu re-inits, %zu point-row images, "
             "%zu decimated direction-row images\n",
             _frames, _rows_seen, _rows_accepted, _fixed ? "fixed" : (_phi ? "initialised" : "not initialised"), _n_fix,
             _n_reinit, _n_pos_updates, _n_dir_updates);
}

void UpdaterRail::log(const std::shared_ptr<State> &state, double t, const char *what, const std::string &pipe, double res, double sigma,
                      double chi2, double thr, int accepted, double gauge, double yaw_off) {
  if (!_log)
    return;
  double phi = NAN, phi_std = NAN;
  if (_phi && _phi->id() >= 0) { // a state (also a Schmidt state)
    phi = _phi->value()(0);
    phi_std = std::sqrt(StateHelper::get_marginal_covariance(state, {_phi})(0, 0));
  } else if (_fixed) {
    phi = _phi_fixed;
    phi_std = 0.0;
  }
  // Model B line (after init_position): q = (anchor_x, anchor_y, 0) + c p(phi) + z e_z + t d(phi)
  double c = NAN, z = NAN, ax = NAN, ay = NAN;
  if (!_half.empty()) {
    c = _line ? _line->value()(0) : _c_rail;
    z = _line ? _line->value()(1) : _z_rail;
    ax = _anchor(0);
    ay = _anchor(1);
  }
  char buf[640];
  std::snprintf(buf, sizeof(buf), "%.9f,%s,%s,%.6g,%.6g,%.6g,%.6g,%d,%.6f,%.6g,%.3g,%.6g,%.6f,%.6f,%.6f,%.6f\n", t, what,
                pipe.c_str(), res * 180.0 / M_PI, sigma * 180.0 / M_PI, chi2, thr, accepted, phi * 180.0 / M_PI,
                phi_std * 180.0 / M_PI, gauge, yaw_off * 180.0 / M_PI, c, z, ax, ay);
  _log << buf;
  _log.flush(); // the node is killed at the end of a run without running the destructor: nothing may stay buffered
}

// per image
bool UpdaterRail::update(std::shared_ptr<State> state, double timestamp) {
  if (_rows.empty())
    return false;
  // rows of this image: stamps match to the nanosecond up to the float conversion of the bag stamp
  const long long t_ns = std::llround(timestamp * 1e9); 
  auto it = _rows.lower_bound(t_ns - 100000); // first entry from t - 0.1ms, auto it = stores (key, and row vector)
  if (it == _rows.end() || std::llabs(it->first - t_ns) > 100000) //.end() is element after the last valid one
    return false;
  //getting clone
  auto clone_it = state->_clones_IMU.find(timestamp);
  if (clone_it == state->_clones_IMU.end() || state->_calib_IMUtoCAM.find(_opt.cam_id) == state->_calib_IMUtoCAM.end())
    return false;
  // rows of this image with enough edge points (min_points); the initialisation has its own minimum
  std::vector<Row> rows;
  for (const Row &row : it->second)
    if (row.N >= _opt.min_points)
      rows.push_back(row);
  if (rows.empty())
    return false;
  // the rail bias is a Schmidt state, but the vision updates move its estimate through its correlation with the
  // attitude: predict with the corrected normal n = n_meas - b_hat x n_meas (H_delta is taken there as well)
  if (_bias) {
    const Eigen::Vector3d b_hat = _bias->value();
    for (Row &row : rows)
      row.n = (row.n - b_hat.cross(row.n)).normalized();
  }
  _frames++;
  _rows_seen += rows.size();
  if (!_phi && !_fixed) {
    if (!_opt.init_direct)
      return try_initialize(state, timestamp, rows);
    if (!init_direct(state, timestamp, rows))
      return false; // still collecting: this image is used for the update once phi is set
  }
  // Model B: lateral offset and height once the tilt is corrected (init_frames accepted images with phi)
  if (_opt.model_b && _fixed && _half.empty() && _acc_since_init >= _opt.init_frames)
    init_position(state, timestamp, rows);

  std::shared_ptr<PoseJPL> clone = clone_it->second;
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot(); //getting current rotation and camera extrinsic
  // phi: the state's value whenever phi is a state (the vision updates move a Schmidt phi through its correlation
  // with the heading, so the prediction must use that value, not the value at the initialisation)
  const double phi = _phi ? _phi->value()(0) : _phi_fixed;
  const Eigen::Vector3d a = R_GtoI * rail_dir(phi); // rail direction, IMU frame
  const Eigen::Vector3d d_C = R_ItoC * a;            // rail direction, camera frame
  const Eigen::Vector3d dphi_C = R_ItoC * R_GtoI * rail_perp(phi);
  const Eigen::Vector3d ez_I = R_GtoI * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d skew_a = skew_x(a);

  std::vector<std::shared_ptr<Type>> order = {clone}; // clone (q, p), phi while it is a state (also a Schmidt state)
  const bool phi_col = !_fixed || _phi_state;
  if (phi_col)
    order.push_back(_phi);
  const int nb = phi_col ? 7 : 6; // first column of the rail bias (Schmidt), if any
  if (_bias)
    order.push_back(_bias);
  const int nl = nb + (_bias ? 3 : 0); // first column of the line offsets c, z (line_state > 0, Model B), if any
  if (_line)
    order.push_back(_line);
  const int nx = nl + (_line ? 2 : 0);
  const Eigen::MatrixXd P = StateHelper::get_marginal_covariance(state, order);

  // all pipes of the image as one measurement: residuals, Jacobians, noise. A direction row per pipe, Model B adds
  // a point row per pipe whose axis position is known (after init_position)
  const int np = (int)rows.size();
  const Eigen::Vector3d p_IinC = state->_calib_IMUtoCAM.at(_opt.cam_id)->pos();
  const Eigen::Vector3d p_CinG = clone->pos() - R_GtoI.transpose() * R_ItoC.transpose() * p_IinC;
  // decimation: point rows only after pos_min_dist of camera travel since the last accepted point rows
  const bool pos_due = !_have_last_pos || _opt.pos_min_dist <= 0.0 || (p_CinG - _last_pos_p).norm() >= _opt.pos_min_dist;
  // direction rows likewise after dir_min_dist, but only once the initialisation is complete (phi fixed, the first
  // init_frames images accepted, Model B: c, z set), so the tilt correction and the position init are unchanged
  const bool init_done = _fixed && _acc_since_init >= _opt.init_frames && (!_opt.model_b || !_half.empty());
  const bool dir_due = _force_update || !init_done || _opt.dir_min_dist <= 0.0 || !_have_last_dir ||
                       (p_CinG - _last_dir_p).norm() >= _opt.dir_min_dist;
  std::vector<int> point_rows; // pipes with a point row
  if (_opt.model_b && _fixed && pos_due)
    for (int k = 0; k < np; k++)
      if (_half.count(rows[k].pipe))
        point_rows.push_back(k);
  const int nd = dir_due ? np : 0; // direction rows of this image (rows 0..nd-1), point rows follow
  const int m = nd + (int)point_rows.size();
  if (m == 0)
    return false; // every row decimated: no update
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m, nx);
  Eigen::VectorXd res(m);
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(m, m);
  std::vector<std::string> names(m);
  for (int k = 0; k < nd; k++) {
    const Row &row = rows[k];
    H.block<1, 3>(k, 0) = row.n.transpose() * R_ItoC * skew_a; // H_theta (orientation) (1x3)
    if (phi_col)
      H(k, 6) = row.n.dot(dphi_C); // H_phi
    if (_bias)
      H.block<1, 3>(k, nb) = -row.n.cross(d_C).transpose(); // H_delta (rotation of the measurement)
    res(k) = -row.n.dot(d_C);
    R(k, k) = d_C.dot(row.C * d_C) + _opt.sigma_m * _opt.sigma_m; //constructing R with cov(n) and sigma_m
    names[k] = row.pipe;
  }
  if (!point_rows.empty()) {
    const Eigen::Vector3d p_IinG = clone->pos();
    const Eigen::Vector3d dG = rail_dir(phi), pG = rail_perp(phi);
    const Eigen::Vector3d A_h(_anchor(0), _anchor(1), 0.0); // the line is given relative to the anchor
    const Eigen::Vector3d rel = p_CinG - A_h;
    const double c_pair = _line ? _line->value()(0) : _c_rail, z_rail = _line ? _line->value()(1) : _z_rail;
    for (size_t j = 0; j < point_rows.size(); j++) {
      const int k = point_rows[j], i = nd + (int)j;
      const Row &row = rows[k];
      const double c_k = c_pair + _half.at(row.pipe);
      // axis point closest to the camera (the residual does not depend on the point along the axis)
      const Eigen::Vector3d q = A_h + c_k * pG + z_rail * Eigen::Vector3d::UnitZ() + dG.dot(rel) * dG;
      const Eigen::Vector3d v = R_GtoI * (q - p_IinG); // IMU frame
      const Eigen::Vector3d q_C = R_ItoC * v + p_IinC;
      const double L = q_C.norm();
      const Eigen::Vector3d u = q_C / L;
      H.block<1, 3>(i, 0) = row.n.transpose() * R_ItoC * skew_x(v) / L;
      H.block<1, 3>(i, 3) = -row.n.transpose() * R_ItoC * R_GtoI / L;
      const Eigen::RowVector3d H_q = -H.block<1, 3>(i, 3); // d h / d q (q enters as q - p_IinG)
      if (phi_col) // phi turns the line about the anchor: dq/dphi, mainly the sideways shift s dphi, s = d^T (p_C - a)
        H(i, 6) = H_q.dot(-c_k * dG + dG.dot(rel) * pG + pG.dot(rel) * dG);
      if (_bias)
        H.block<1, 3>(i, nb) = -row.n.cross(u).transpose();
      if (_line) { // dq/dc = p, dq/dz = e_z
        H(i, nl) = H_q.dot(pG);
        H(i, nl + 1) = H_q(2);
      }
      res(i) = -row.n.dot(u);
      R(i, i) = u.dot(row.C * u) + _opt.sigma_m * _opt.sigma_m + std::pow(_opt.pos_sigma / L, 2);
      if (k < nd)
        R(k, i) = R(i, k) = d_C.dot(row.C * u); // both rows use the same normal
      names[i] = row.pipe + "@p";
    }
  }
  
  // Gating and Update


  // one chi2 test for the image (m DOF): either all pipes or none. A test per pipe let one pipe through and pushed
  // the error the other pipe disagreed on (a tilt) into heading and phi, after which the other pipe failed for good.
  const Eigen::MatrixXd S = H * P * H.transpose() + R;
  const Eigen::LLT<Eigen::MatrixXd> llt(S);
  const double chi2 = res.dot(llt.solve(res)); //mahalanobis distance with cholesky composition (S is symmetric and positive semidefinit)
  const double thr = _opt.chi2_multiplier * chi2_95(m); //95% check
  const bool forced = _force_update; // first image after a direct initialisation, without its chi2 test
  _force_update = false;
  // without the gate every image is used (no outliers in the oracle data); chi2 is then only logged
  const bool ok = forced || !_opt.chi2_gate || chi2 <= thr;

  // diagnostic: heading offset that explains the residuals alone (h: residual of a unit heading error)
  const Eigen::VectorXd h_yaw = H.leftCols(3) * ez_I;
  const Eigen::VectorXd Si_h = llt.solve(h_yaw);
  const double e_yaw = Si_h.dot(res) / Si_h.dot(h_yaw);
  for (int k = 0; k < m; k++) {
    const double gauge = !phi_col ? NAN : (H.block<1, 3>(k, 0) * ez_I)(0) + H(k, 6);
    log(state, timestamp, forced ? "update_init" : "update", names[k], res(k), std::sqrt(R(k, k)), chi2, thr, ok, gauge, e_yaw);
  }
  if (!ok) {
    return on_reject(state, timestamp); // true if a re-initialisation changed the state
  }
  std::vector<std::shared_ptr<Type>> schmidt;
  if (_schmidt)
    schmidt.push_back(_phi);
  if (_line && _opt.line_state == 1)
    schmidt.push_back(_line);
  if (_bias)
    schmidt.push_back(_bias);
  StateHelper::EKFUpdate(state, order, H, res, R, schmidt);
  _rows_accepted += m;
  if (!point_rows.empty()) {
    _have_last_pos = true;
    _last_pos_p = p_CinG;
    _n_pos_updates++;
  }
  if (nd > 0 && init_done) {
    _have_last_dir = true;
    _last_dir_p = p_CinG;
    _n_dir_updates++;
  }
  _streak = 0;
  _acc_since_init++;
  if (!_fixed && _opt.fix_after > 0.0 && timestamp - _init_t >= _opt.fix_after && _acc_since_init >= _opt.fix_min_accepted)
    fix_phi(state, timestamp);
  return true;
}

void UpdaterRail::fix_phi(std::shared_ptr<State> state, double timestamp) {
  // heading std (rotation about the world vertical, JPL error in the IMU frame) before and after, for the log
  auto heading_std = [&]() {
    const Eigen::Vector3d ez_I = state->_imu->Rot() * Eigen::Vector3d::UnitZ();
    return std::sqrt(ez_I.dot(StateHelper::get_marginal_covariance(state, {state->_imu->q()}) * ez_I));
  };
  const double std_before = heading_std();
  // phi = phi_hat, residual 0, noise (1e-6 rad)^2: the state does not move, the covariance is conditioned on phi
  const Eigen::MatrixXd H = Eigen::MatrixXd::Ones(1, 1);
  const Eigen::VectorXd res = Eigen::VectorXd::Zero(1);
  const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 1e-12);
  StateHelper::EKFUpdate(state, {_phi}, H, res, R);
  _phi_fixed = _phi->value()(0);
  StateHelper::marginalize(state, _phi);
  _phi = nullptr;
  _fixed = true;
  _n_fix++;
  const double std_after = heading_std();
  // res_deg / sigma_deg: heading std before / after, accepted: accepted images since the initialisation
  log(state, timestamp, "fix", "", std_before, std_after, NAN, NAN, _acc_since_init, NAN);
  PRINT_INFO(GREEN "[RAIL]: phi fixed at %.4f deg at %.3f s, heading std %.4f -> %.4f deg\n" RESET, _phi_fixed * 180.0 / M_PI,
             timestamp, std_before * 180.0 / M_PI, std_after * 180.0 / M_PI);
}

bool UpdaterRail::on_reject(std::shared_ptr<State> state, double timestamp) {
  if (_streak++ == 0)
    _streak_t0 = timestamp;
  if (_opt.reinit_after > 0.0 && timestamp - _streak_t0 >= _opt.reinit_after) {
    reset_phi(state, timestamp, "reinit");
    return true;
  }
  return false;
}

void UpdaterRail::reset_phi(std::shared_ptr<State> state, double timestamp, const char *what) {
  log(state, timestamp, what, "", NAN, NAN, NAN, NAN, _streak, NAN);
  if (_phi)
    StateHelper::marginalize(state, _phi); // a state (also a Schmidt state); a fixed phi is only a constant
  _fixed = false;
  _schmidt = false;
  _phi_state = false;
  _phi = nullptr;
  if (_line)
    StateHelper::marginalize(state, _line);
  _line = nullptr;
  _streak = 0;
  _n_reinit++;
  _init_phis.clear();
  _force_update = false;
  _half.clear();
  _have_last_pos = false;
  _pos_n = 0;
  PRINT_INFO(YELLOW "[RAIL]: %s at %.3f s, phi removed, initialising again\n" RESET, what, timestamp);
}

std::vector<double> UpdaterRail::pipe_directions(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows) {
  if (rows.size() < 2)
    return {}; // wait for a frame with both pipes: the second one checks the first
  // wait for long pipe pieces: as the pipes come into view (row start, after a gap) an image fixes the tilt across
  // the rail only to ~0.15 deg, a second later to ~0.014 deg; initialising on a weak image lets a large tilt error in
  for (const Row &row : rows)
    if (row.N < _opt.init_min_points)
      return {};
  std::shared_ptr<PoseJPL> clone = state->_clones_IMU.at(timestamp);
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot();
  const Eigen::Vector3d up_C = R_ItoC * R_GtoI * Eigen::Vector3d::UnitZ();

  // direction of each pipe from its plane and gravity: horizontal and in the plane -> d_C ~ n x up_C
  std::vector<double> phis;
  for (const Row &row : rows) {
    Eigen::Vector3d d_C = row.n.cross(up_C);
    if (d_C.norm() < 0.1)
      return {}; // plane nearly horizontal: camera at rail height
    const Eigen::Vector3d d_G = R_GtoI.transpose() * R_ItoC.transpose() * d_C.normalized();
    phis.push_back(std::atan2(d_G(1), d_G(0)));
  }
  // row consistency check
  for (size_t k = 1; k < phis.size(); k++) {
    if (dir_diff(phis[0], phis[k]) > _opt.init_max_disagreement) {
      log(state, timestamp, "init_disagree", rows[k].pipe, dir_diff(phis[0], phis[k]), 0, NAN, NAN, 0, NAN);
      return {};
    }
  }
  return phis;
}

bool UpdaterRail::init_direct(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows) {
  const std::vector<double> phis = pipe_directions(state, timestamp, rows);
  if (phis.empty())
    return false;
  double phi_img = phis[0]; // mean of the pipes, modulo pi
  for (size_t k = 1; k < phis.size(); k++)
    phi_img += wrap_half(phis[k] - phis[0]) / (double)phis.size();
  _init_phis.push_back(phi_img);
  if ((int)_init_phis.size() < std::max(1, _opt.init_frames))
    return false;
  double mean = 0.0;
  for (double p : _init_phis)
    mean += wrap_half(p - _init_phis[0]) / (double)_init_phis.size();
  double spread = 0.0;
  for (double p : _init_phis)
    spread = std::max(spread, std::fabs(wrap_half(p - _init_phis[0] - mean)));
  _phi_fixed = _init_phis[0] + mean;
  _fixed = true;
  _init_phis.clear();
  _init_t = timestamp;
  _acc_since_init = 0;
  _force_update = !_opt.init_check;
  _half.clear();
  _have_last_pos = false;
  _pos_n = 0;
  std::shared_ptr<PoseJPL> clone = state->_clones_IMU.at(timestamp);
  if (_opt.bias_schmidt_sigma > 0.0 && !_bias) {
    // rail measurement rotation: covariance sigma^2 I, no cross-covariance (H_R = 0), value 0; kept across re-inits
    auto bias = std::make_shared<Vec>(3);
    bias->set_value(Eigen::VectorXd::Zero(3));
    bias->set_fej(Eigen::VectorXd::Zero(3));
    const double s2 = _opt.bias_schmidt_sigma * _opt.bias_schmidt_sigma;
    StateHelper::initialize_invertible(state, bias, {clone}, Eigen::MatrixXd::Zero(3, 6), Eigen::MatrixXd::Identity(3, 3),
                                       s2 * Eigen::MatrixXd::Identity(3, 3), Eigen::VectorXd::Zero(3));
    _bias = bias;
    PRINT_INFO(GREEN "[RAIL]: rail measurement rotation a Schmidt state, std %.3f deg per axis\n" RESET, _opt.bias_schmidt_sigma * 180.0 / M_PI);
  }
  if ((_opt.line_state > 0 || (_opt.phi_schmidt_sigma > 0.0 && _bias)) && !_phi) {
    // Schmidt phi (only with the Schmidt rail bias: alone it moves with the heading and changes nothing): pseudo-measurement phi - e_z,I^T theta - g^T delta = const with noise sigma^2 (heading and phi move
    // together, the gauge of the direction rows; phi was measured with the rotated normals, so it also carries the
    // rail bias delta: g = d phi_img / d delta of this image, numerically, with n_meas = n + delta x n as in H_delta).
    // var(phi) = var(heading) + g^T P_delta g + sigma^2, cov(phi, x) = cov(heading, x) - g^T cov(delta, x)
    // line_state > 0: also without the bias (then H_R has only the heading part)
    const Eigen::Vector3d ez_I = clone->Rot() * Eigen::Vector3d::UnitZ();
    std::vector<std::shared_ptr<Type>> order = {clone};
    if (_bias)
      order.push_back(_bias);
    Eigen::MatrixXd H_R = Eigen::MatrixXd::Zero(1, _bias ? 9 : 6), H_L = Eigen::MatrixXd::Ones(1, 1);
    H_R.block<1, 3>(0, 0) = -ez_I.transpose();
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    if (_bias) {
      const Eigen::Matrix3d R_GtoI = clone->Rot();
      const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot();
      const Eigen::Vector3d up_C = R_ItoC * R_GtoI * Eigen::Vector3d::UnitZ();
      auto phi_of = [&](const Eigen::Vector3d &n) { // as pipe_directions
        const Eigen::Vector3d d_G = R_GtoI.transpose() * R_ItoC.transpose() * n.cross(up_C).normalized();
        return std::atan2(d_G(1), d_G(0));
      };
      const double eps = 1e-6;
      for (const Row &row : rows)
        for (int i = 0; i < 3; i++)
          g(i) += wrap_half(phi_of(row.n + eps * Eigen::Vector3d::Unit(i).cross(row.n)) - phi_of(row.n)) / eps / (double)rows.size();
      // phi_hat = phi_img(n + b x n) = phi_true + g^T b, so phi_err = phi_true - phi_hat = e_z,I^T theta_err - g^T b_err;
      // initialize_invertible sets x_L = -H_L^-1 H_R x_R, hence +g^T here (sign checked numerically, 2026-12-10)
      H_R.block<1, 3>(0, 6) = g.transpose();
    }
    const double sphi = _opt.phi_schmidt_sigma > 0.0 ? _opt.phi_schmidt_sigma : kPhiInitSigma;
    const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, sphi * sphi);
    auto phi = std::make_shared<Vec>(1);
    Eigen::VectorXd v(1);
    v << _phi_fixed;
    phi->set_value(v);
    phi->set_fej(v);
    StateHelper::initialize_invertible(state, phi, order, H_R, H_L, R, Eigen::VectorXd::Zero(1));
    _phi = phi;
    _phi_state = true;
    _schmidt = _opt.line_state != 2; // legacy (line_state 0 with the bias) and line_state 1: consider; 2: estimated
    PRINT_INFO(GREEN "[RAIL]: phi a %s state, d phi / d delta = (%.3f, %.3f, %.3f)\n" RESET,
               _schmidt ? "Schmidt" : "estimated", g(0), g(1), g(2));
  }
  // res_deg: largest deviation of an image from the mean
  log(state, timestamp, "init", rows[0].pipe, spread, NAN, NAN, NAN, _opt.init_frames, NAN);
  PRINT_INFO(GREEN "[RAIL]: phi set to %.4f deg from %d images (largest deviation %.4f deg), %s\n" RESET,
             _phi_fixed * 180.0 / M_PI, _opt.init_frames, spread * 180.0 / M_PI,
             _phi_state ? (_schmidt ? "a Schmidt state" : "an estimated state") : "a constant");
  if (_phi_state)
    PRINT_INFO(GREEN "[RAIL]: phi state: std %.4f deg (heading, rail bias + %.3f deg)\n" RESET,
               std::sqrt(StateHelper::get_marginal_covariance(state, {_phi})(0, 0)) * 180.0 / M_PI,
               (_opt.phi_schmidt_sigma > 0.0 ? _opt.phi_schmidt_sigma : kPhiInitSigma) * 180.0 / M_PI);
  return true;
}

void UpdaterRail::init_position(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows) {
  if (rows.size() != 2)
    return;
  for (const Row &row : rows)
    if (row.N < _opt.init_min_points)
      return;
  if (_pos_n == 0) {
    _pos_names[0] = rows[0].pipe;
    _pos_names[1] = rows[1].pipe;
    for (int a = 0; a < 2; a++) {
      _pos_A[a].setZero();
      _pos_b[a].setZero();
    }
    _pos_cam_z = 0.0;
  }
  const Row *r[2] = {nullptr, nullptr};
  for (const Row &row : rows)
    for (int j = 0; j < 2; j++)
      if (row.pipe == _pos_names[j])
        r[j] = &row;
  if (!r[0] || !r[1])
    return; // another pair: wait for the first one
  std::shared_ptr<PoseJPL> clone = state->_clones_IMU.at(timestamp);
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot();
  const Eigen::Vector3d p_CinG = clone->pos() - R_GtoI.transpose() * R_ItoC.transpose() * state->_calib_IMUtoCAM.at(_opt.cam_id)->pos();
  const double phi_now = _phi ? _phi->value()(0) : _phi_fixed;
  const Eigen::Vector3d pG = rail_perp(phi_now);
  // n_G^T (c_k p + z e_z - p_CinG) = 0 with c_k = c + s_k w / 2, for both side assignments s = (+1, -1), (-1, +1)
  for (int a = 0; a < 2; a++) {
    for (int j = 0; j < 2; j++) {
      const double s_k = ((j == 0) == (a == 0)) ? 1.0 : -1.0;
      const Eigen::Vector3d n_G = R_GtoI.transpose() * R_ItoC.transpose() * r[j]->n;
      const Eigen::Vector2d row(n_G.dot(pG), n_G(2));
      const double rhs = n_G.dot(p_CinG) - n_G.dot(pG) * s_k * 0.5 * _opt.pipe_spacing;
      _pos_A[a] += row * row.transpose();
      _pos_b[a] += row * rhs;
    }
  }
  _pos_cam_z += p_CinG(2);
  if (++_pos_n < std::max(1, _opt.init_frames))
    return;
  // the rails lie below the camera only for the right assignment (the other one crosses the rays above it)
  Eigen::Vector2d x[2];
  for (int a = 0; a < 2; a++)
    x[a] = _pos_A[a].ldlt().solve(_pos_b[a]);
  const int a = x[0](1) < x[1](1) ? 0 : 1;
  const double s0 = a == 0 ? 1.0 : -1.0;
  _half[_pos_names[0]] = s0 * 0.5 * _opt.pipe_spacing;
  _half[_pos_names[1]] = -s0 * 0.5 * _opt.pipe_spacing;
  // the line is kept relative to the anchor a (camera position now): q = a_h + c p + z e_z + t d, a_h = (a_x, a_y, 0).
  // A phi error then turns it about the camera, so the heading moves phi alone and c only follows the position
  _anchor = p_CinG;
  const Eigen::Vector3d A_h(_anchor(0), _anchor(1), 0.0);
  _c_rail = x[a](0) - pG.dot(A_h);
  _z_rail = x[a](1);
  if (_opt.line_state > 0) {
    // c, z as states, with the cross-covariance of their source: the axis point q near the camera was found from the
    // camera, so q_true - q_hat = dp_I + dtheta_G x w_G + [r_G]_x R_CtoG delta (w_G = q - p_IinG, r_G = q - p_CinG,
    // dtheta_G = R_GtoI^T dtheta the JPL attitude error in the world frame, delta the rail bias as in H_delta), and
    // c = p^T (q - a_h), z = e_z^T q. initialize_invertible sets x_L = -H_L^-1 H_R x_R, so H_R = -J
    const Eigen::Vector3d ez = Eigen::Vector3d::UnitZ(), dG = rail_dir(phi_now);
    const Eigen::Vector3d q = A_h + _c_rail * pG + _z_rail * ez + dG.dot(p_CinG - A_h) * dG;
    const Eigen::Vector3d w_G = q - clone->pos(), r_G = q - p_CinG;
    Eigen::Matrix<double, 2, 3> Pr;
    Pr.row(0) = pG.transpose();
    Pr.row(1) = ez.transpose();
    std::vector<std::shared_ptr<Type>> order = {clone};
    if (_bias)
      order.push_back(_bias);
    Eigen::MatrixXd H_R = Eigen::MatrixXd::Zero(2, _bias ? 9 : 6);
    H_R.block<2, 3>(0, 0) = Pr * skew_x(w_G) * R_GtoI.transpose(); // -(Pr (-[w]_x R^T))
    H_R.block<2, 3>(0, 3) = -Pr;
    if (_bias)
      H_R.block<2, 3>(0, 6) = -Pr * skew_x(r_G) * R_GtoI.transpose() * R_ItoC.transpose();
    auto line = std::make_shared<Vec>(2);
    Eigen::VectorXd v(2);
    v << _c_rail, _z_rail;
    line->set_value(v);
    line->set_fej(v);
    const double s2 = _opt.line_init_sigma * _opt.line_init_sigma;
    StateHelper::initialize_invertible(state, line, order, H_R, Eigen::MatrixXd::Identity(2, 2), s2 * Eigen::MatrixXd::Identity(2, 2),
                                       Eigen::VectorXd::Zero(2));
    _line = line;
    const Eigen::Matrix2d Pl = StateHelper::get_marginal_covariance(state, {_line});
    PRINT_INFO(GREEN "[RAIL]: c, z %s states, std %.4f / %.4f m\n" RESET, _opt.line_state == 1 ? "Schmidt" : "estimated",
               std::sqrt(Pl(0, 0)), std::sqrt(Pl(1, 1)));
  }
  // res_deg / sigma_deg: c / z [m] (log converts rad to deg, so pass them pre-scaled)
  log(state, timestamp, "init_pos", _pos_names[0], x[a](0) * M_PI / 180.0, _z_rail * M_PI / 180.0, NAN, NAN, _pos_n, NAN);
  PRINT_INFO(GREEN "[RAIL]: rail pair %s/%s at lateral offset %.3f m, height %.3f m (camera %.3f m above), %d images\n" RESET,
             _pos_names[0].c_str(), _pos_names[1].c_str(), x[a](0), _z_rail, _pos_cam_z / _pos_n - _z_rail, _pos_n);
}

bool UpdaterRail::try_initialize(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows) {
  const std::vector<double> phis = pipe_directions(state, timestamp, rows);
  if (phis.empty())
    return false;
  std::shared_ptr<PoseJPL> clone = state->_clones_IMU.at(timestamp);
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot();
  const double phi0 = phis[0];

  // linearise at phi0, whiten every row (initialize needs isotropic noise)
  const Eigen::Vector3d a = R_GtoI * rail_dir(phi0);
  const Eigen::Vector3d d_C = R_ItoC * a;
  const Eigen::Vector3d dphi_C = R_ItoC * R_GtoI * rail_perp(phi0);
  const Eigen::Matrix3d skew_a = skew_x(a);
  const int m = (int)rows.size();
  Eigen::MatrixXd H_R = Eigen::MatrixXd::Zero(m, 6), H_L(m, 1), R = Eigen::MatrixXd::Identity(m, m);
  Eigen::VectorXd res(m);
  for (int k = 0; k < m; k++) {
    const double sigma = std::sqrt(d_C.dot(rows[k].C * d_C) + _opt.sigma_m * _opt.sigma_m);
    H_R.block<1, 3>(k, 0) = rows[k].n.transpose() * R_ItoC * skew_a / sigma;
    H_L(k, 0) = rows[k].n.dot(dphi_C) / sigma;
    res(k) = -rows[k].n.dot(d_C) / sigma;
  }
  auto phi = std::make_shared<Vec>(1);
  Eigen::VectorXd v(1);
  v << phi0;
  phi->set_value(v);
  phi->set_fej(v);
  std::vector<std::shared_ptr<Type>> order = {clone};
  // without the check the initialisation's update (the tilt across the rail) is always applied: the filter's tilt is
  // often wrong by several sigma (accelerometer bias prior), and the rows are the better information
  const double init_mult = _opt.init_check ? _opt.chi2_multiplier : std::numeric_limits<double>::infinity();
  if (!StateHelper::initialize(state, phi, order, H_R, H_L, R, res, init_mult)) {
    log(state, timestamp, "init_chi2", rows[0].pipe, NAN, NAN, NAN, NAN, 0, NAN);
    return false;
  }
  _phi = phi;
  _rows_accepted += m;
  _init_t = timestamp;
  _acc_since_init = 1;
  log(state, timestamp, "init", rows[0].pipe, 0, NAN, NAN, NAN, 1, NAN);
  PRINT_INFO(GREEN "[RAIL]: phi initialised at %.3f deg (+-%.3f deg) from %d pipes\n" RESET, _phi->value()(0) * 180.0 / M_PI,
             std::sqrt(StateHelper::get_marginal_covariance(state, {_phi})(0, 0)) * 180.0 / M_PI, m);
  return true;
}
