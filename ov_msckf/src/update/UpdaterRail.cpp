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

/// angle between two rail directions, modulo pi (a rail has no orientation), a, b in rad
double dir_diff(double a, double b) {
  double d = std::fmod(std::fabs(a - b), M_PI);
  return std::min(d, M_PI - d);
}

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
    _rows[std::stoll(v.at(it))].push_back(r); //push into row map, timestamp (string to longlong)
    n++;
  }
  //Log
  PRINT_INFO(GREEN "[RAIL]: model A, %zu axis rows in %zu images from %s (sigma_m %.3f deg, chi2 x%.1f, cam%d)\n" RESET, n,_rows.size(), _opt.meas_file.c_str(), _opt.sigma_m * 180.0 / M_PI, _opt.chi2_multiplier, _opt.cam_id);
  if (!_opt.log_file.empty()) {
    _log.open(_opt.log_file, std::ofstream::out | std::ofstream::trunc);
    if (_log)
      _log << "t,what,pipe,res_deg,sigma_deg,chi2,chi2_thr,accepted,phi_deg,phi_std_deg,gauge\n";
    else
      PRINT_WARNING(YELLOW "[RAIL]: cannot write the log '%s'\n" RESET, _opt.log_file.c_str());
  }
}
// destructor
UpdaterRail::~UpdaterRail() {
  PRINT_INFO("[RAIL]: %zu images with rail rows, %zu rows, %zu accepted, phi %s\n", _frames, _rows_seen, _rows_accepted,
             _phi ? "initialised" : "never initialised");
}

void UpdaterRail::log(const std::shared_ptr<State> &state, double t, const char *what, const std::string &pipe, double res, double sigma,
                      double chi2, double thr, int accepted, double gauge) {
  if (!_log)
    return;
  double phi = NAN, phi_std = NAN;
  if (_phi && _phi->id() >= 0) {
    phi = _phi->value()(0);
    phi_std = std::sqrt(StateHelper::get_marginal_covariance(state, {_phi})(0, 0));
  }
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%.9f,%s,%s,%.6g,%.6g,%.6g,%.6g,%d,%.6f,%.6g,%.3g\n", t, what, pipe.c_str(), res * 180.0 / M_PI,
                sigma * 180.0 / M_PI, chi2, thr, accepted, phi * 180.0 / M_PI, phi_std * 180.0 / M_PI, gauge);
  _log << buf;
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
  const std::vector<Row> &rows = it->second; //image with pipe data
  _frames++;
  _rows_seen += rows.size();
  if (!_phi)
    return try_initialize(state, timestamp, rows);

  std::shared_ptr<PoseJPL> clone = clone_it->second;
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot(); //getting current rotation and camera extrinsic
  const double phi = _phi->value()(0); //first element
  const Eigen::Vector3d a = R_GtoI * rail_dir(phi); // rail direction, IMU frame
  const Eigen::Vector3d d_C = R_ItoC * a;            // rail direction, camera frame
  const Eigen::Vector3d dphi_C = R_ItoC * R_GtoI * rail_perp(phi);
  const Eigen::Vector3d ez_I = R_GtoI * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d skew_a = skew_x(a);

  std::vector<std::shared_ptr<Type>> order = {clone, _phi}; //state variables that get updated (position (independent), orientation, phi = 7)
  const Eigen::MatrixXd P = StateHelper::get_marginal_covariance(state, order); // 7 x 7: clone (q, p), phi

  // all pipes of the image as one measurement: residuals, Jacobians, noise
  const int m = (int)rows.size();
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m, 7);
  Eigen::VectorXd res(m); // one residual per pipe (mostly 2)
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(m, m); // independent R matrix (diagonals get filled)
  for (int k = 0; k < m; k++) {
    const Row &row = rows[k];
    H.block<1, 3>(k, 0) = row.n.transpose() * R_ItoC * skew_a; // H_theta (orientation) (1x3)
    H(k, 6) = row.n.dot(dphi_C); // H_phi
    res(k) = -row.n.dot(d_C);
    R(k, k) = d_C.dot(row.C * d_C) + _opt.sigma_m * _opt.sigma_m; //constructing R with cov(n) and sigma_m
  }
  
  // Gating and Update


  // one chi2 test for the image (m DOF): either all pipes or none. A test per pipe let one pipe through and pushed
  // the error the other pipe disagreed on (a tilt) into heading and phi, after which the other pipe failed for good.
  const Eigen::MatrixXd S = H * P * H.transpose() + R;
  const double chi2 = res.dot(S.llt().solve(res)); //mahalanobis distance with cholesky composition (S is symmetric and positive semidefinit)
  const double thr = _opt.chi2_multiplier * chi2_95(m); //95% check
  const int ok = chi2 <= thr;
  for (int k = 0; k < m; k++) {
    const double gauge = (H.block<1, 3>(k, 0) * ez_I)(0) + H(k, 6);
    log(state, timestamp, "update", rows[k].pipe, res(k), std::sqrt(R(k, k)), chi2, thr, ok, gauge);
  }
  if (!ok)
    return false;
  StateHelper::EKFUpdate(state, order, H, res, R);
  _rows_accepted += m;
  return true;
}

bool UpdaterRail::try_initialize(std::shared_ptr<State> state, double timestamp, const std::vector<Row> &rows) {
  if (rows.size() < 2)
    return false; // wait for a frame with both pipes: the second one checks the first
  std::shared_ptr<PoseJPL> clone = state->_clones_IMU.at(timestamp);
  const Eigen::Matrix3d R_GtoI = clone->Rot();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(_opt.cam_id)->Rot();
  const Eigen::Vector3d up_C = R_ItoC * R_GtoI * Eigen::Vector3d::UnitZ();

  // direction of each pipe from its plane and gravity: horizontal and in the plane -> d_C ~ n x up_C
  std::vector<double> phis;
  // each pipe is checked
  for (const Row &row : rows) {
    Eigen::Vector3d d_C = row.n.cross(up_C);
    if (d_C.norm() < 0.1)
      return false; // plane nearly horizontal: camera at rail height
    const Eigen::Vector3d d_G = R_GtoI.transpose() * R_ItoC.transpose() * d_C.normalized();
    phis.push_back(std::atan2(d_G(1), d_G(0)));
  }
  // row consistency check
  for (size_t k = 1; k < phis.size(); k++) {
    if (dir_diff(phis[0], phis[k]) > _opt.init_max_disagreement) {
      log(state, timestamp, "init_disagree", rows[k].pipe, dir_diff(phis[0], phis[k]), 0, NAN, NAN, 0, NAN);
      return false;
    }
  }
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
  if (!StateHelper::initialize(state, phi, order, H_R, H_L, R, res, _opt.chi2_multiplier)) {
    log(state, timestamp, "init_chi2", rows[0].pipe, NAN, NAN, NAN, NAN, 0, NAN);
    return false;
  }
  _phi = phi;
  _rows_accepted += m;
  log(state, timestamp, "init", rows[0].pipe, 0, NAN, NAN, NAN, 1, NAN);
  PRINT_INFO(GREEN "[RAIL]: phi initialised at %.3f deg (+-%.3f deg) from %d pipes\n" RESET, _phi->value()(0) * 180.0 / M_PI,
             std::sqrt(StateHelper::get_marginal_covariance(state, {_phi})(0, 0)) * 180.0 / M_PI, m);
  return true;
}
