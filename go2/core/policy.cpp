#include "policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>

namespace navrl_go2 {

Observation make_observation(const Vec2& robot, const Vec2& velocity, double height, const Vec2& goal,
                             const Vec2& goal_dir, const std::array<double, kRays>& ranges,
                             std::vector<PolicyObstacle> obstacles, double width_margin) {
  Observation o;
  const Vec2 gx = goal_dir.normalized(), gy(-gx.y(), gx.x());
  const Vec2 d = goal - robot;
  const double dist = std::max(d.norm(), 1e-6);
  o.state = {static_cast<float>(d.dot(gx) / dist), static_cast<float>(d.dot(gy) / dist), 0.0f,
             static_cast<float>(d.norm()),         0.0f,
             static_cast<float>(velocity.dot(gx)), static_cast<float>(velocity.dot(gy)), 0.0f};
  // What blocks the robot is shown as a wall over the full height, as the pillars of the training look: all four beams
  // of a direction end at the same horizontal distance.
  for (int i = 0; i < kRays; ++i)
    for (int k = 0; k < kBeams; ++k)
      o.scan[i * kBeams + k] = static_cast<float>(kScanRange - std::min(kScanRange, ranges[i] / std::cos(kBeamAngle[k])));

  std::sort(obstacles.begin(), obstacles.end(), [&](const PolicyObstacle& a, const PolicyObstacle& b) {
    return (a.p - robot).squaredNorm() < (b.p - robot).squaredNorm();
  });
  int n = 0;
  for (const PolicyObstacle& ob : obstacles) {
    const Vec2 r = ob.p - robot;
    if (n == kDyn || r.norm() > kScanRange) break;
    const bool tall = ob.top > 1.0;
    const double z = tall ? 0.0 : 0.5 * ob.top - height;
    const double r3 = std::max(std::hypot(r.norm(), z), 1e-6);
    const double cls = std::min(3.0, std::max(0.0, std::ceil((ob.width + width_margin) / 0.25) - 1.0));
    const float row[kDynDim] = {static_cast<float>(r.dot(gx) / r3), static_cast<float>(r.dot(gy) / r3),
                                static_cast<float>(z / r3),         static_cast<float>(r.norm()),
                                static_cast<float>(z),              static_cast<float>(ob.v.dot(gx)),
                                static_cast<float>(ob.v.dot(gy)),   0.0f,
                                static_cast<float>(cls),            tall ? 0.0f : 1.0f};
    std::copy(row, row + kDynDim, o.dyn.begin() + n * kDynDim);
    ++n;
  }
  return o;
}

// File: "NAVRL01\n", then for each tensor: name length, name, number of dimensions, dimensions (int32), float32 data.
bool Policy::load(const std::string& path, std::string* error) {
  std::ifstream f(path, std::ios::binary);
  char magic[8];
  if (!f.read(magic, 8) || std::memcmp(magic, "NAVRL01\n", 8) != 0) {
    *error = "not a policy file: " + path;
    return false;
  }
  std::map<std::string, Matrix> t;
  int32_t len;
  while (f.read(reinterpret_cast<char*>(&len), 4)) {
    std::string name(len, ' ');
    int32_t nd = 0, dims[4] = {1, 1, 1, 1};
    f.read(&name[0], len);
    f.read(reinterpret_cast<char*>(&nd), 4);
    if (nd < 1 || nd > 4) break;
    f.read(reinterpret_cast<char*>(dims), 4 * nd);
    Matrix m(dims[0], dims[1] * dims[2] * dims[3]);
    if (!f.read(reinterpret_cast<char*>(m.data()), 4 * m.size())) break;
    t[name] = std::move(m);
  }
  bool ok = true;
  const auto get = [&](const std::string& name, int rows, int cols) {
    const auto it = t.find(name);
    if (it == t.end() || it->second.rows() != rows || it->second.cols() != cols) {
      if (ok) *error = path + ": tensor " + name + " is missing or has another shape";
      ok = false;
      return Matrix(Matrix::Zero(rows, cols));
    }
    return it->second;
  };
  const auto vec = [&](const std::string& name, int n) { return Vector(get(name, n, 1).col(0)); };
  const std::string fe = "feature_extractor.";
  const int in[3] = {1, 4, 16}, out[3] = {4, 16, 16};
  for (int i = 0; i < 3; ++i) {
    const std::string n = fe + "cnn." + std::to_string(2 * i);
    conv_[i] = {get(n + ".weight", out[i], in[i] * 15), vec(n + ".bias", out[i])};
  }
  cnn_ = {get(fe + "cnn.7.weight", 128, 288), vec(fe + "cnn.7.bias", 128)};
  cnn_n_ = {vec(fe + "cnn.8.weight", 128), vec(fe + "cnn.8.bias", 128)};
  const int dw[3] = {kDyn * kDynDim, 128, 64}, mw[3] = {200, 256, 256};
  for (int i = 0; i < 2; ++i) {
    const std::string d = fe + "dyn.1.", m = fe + "mlp.", a = std::to_string(3 * i), b = std::to_string(3 * i + 2);
    dyn_[i] = {get(d + a + ".weight", dw[i + 1], dw[i]), vec(d + a + ".bias", dw[i + 1])};
    dyn_n_[i] = {vec(d + b + ".weight", dw[i + 1]), vec(d + b + ".bias", dw[i + 1])};
    mlp_[i] = {get(m + a + ".weight", mw[i + 1], mw[i]), vec(m + a + ".bias", mw[i + 1])};
    mlp_n_[i] = {vec(m + b + ".weight", mw[i + 1]), vec(m + b + ".bias", mw[i + 1])};
  }
  alpha_ = {get("actor.alpha_layer.weight", 3, 256), vec("actor.alpha_layer.bias", 3)};
  beta_ = {get("actor.beta_layer.weight", 3, 256), vec("actor.beta_layer.bias", 3)};
  return ok;
}

void Policy::norm(const Norm& n, Vector* x) {
  const float mean = x->mean();
  *x = (x->array() - mean).matrix();
  const float var = x->squaredNorm() / static_cast<float>(x->size());
  *x = (x->array() / std::sqrt(var + 1e-5f) * n.w.array() + n.b.array()).matrix();
}

std::array<double, 3> Policy::forward(const Observation& obs) const {
  // Convolutions with kernel 5 x 3 and padding 2, 1 over the 36 x 4 scan. Data: [channel][ray][beam].
  std::vector<float> x(obs.scan.begin(), obs.scan.end()), y;
  int ch = 1, h = kRays, w = kBeams;
  const int stride_h[3] = {1, 2, 2}, stride_w[3] = {1, 1, 2};
  Vector patch;
  for (int l = 0; l < 3; ++l) {
    const int oc = static_cast<int>(conv_[l].w.rows()), oh = (h - 1) / stride_h[l] + 1, ow = (w - 1) / stride_w[l] + 1;
    y.assign(static_cast<size_t>(oc) * oh * ow, 0.0f);
    patch.resize(ch * 15);
    for (int i = 0; i < oh; ++i)
      for (int j = 0; j < ow; ++j) {
        for (int c = 0; c < ch; ++c)
          for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 3; ++b) {
              const int r = i * stride_h[l] + a - 2, q = j * stride_w[l] + b - 1;
              patch[(c * 5 + a) * 3 + b] = r < 0 || q < 0 || r >= h || q >= w ? 0.0f : x[(c * h + r) * w + q];
            }
        const Vector v = conv_[l].w * patch + conv_[l].b;
        for (int c = 0; c < oc; ++c) y[(c * oh + i) * ow + j] = v[c] > 0.0f ? v[c] : std::expm1(v[c]);  // ELU
      }
    x.swap(y);
    ch = oc;
    h = oh;
    w = ow;
  }
  const auto leaky = [](float v) { return v > 0.0f ? v : 0.01f * v; };
  Vector f = cnn_.w * Eigen::Map<const Vector>(x.data(), x.size()) + cnn_.b;
  norm(cnn_n_, &f);
  Vector d = Eigen::Map<const Vector>(obs.dyn.data(), obs.dyn.size());
  for (int i = 0; i < 2; ++i) {
    d = (dyn_[i].w * d + dyn_[i].b).unaryExpr(leaky);
    norm(dyn_n_[i], &d);
  }
  Vector z(200);
  z << f, Eigen::Map<const Vector>(obs.state.data(), kStateDim), d;
  for (int i = 0; i < 2; ++i) {
    z = (mlp_[i].w * z + mlp_[i].b).unaryExpr(leaky);
    norm(mlp_n_[i], &z);
  }
  const auto softplus = [](float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); };
  const Vector a = alpha_.w * z + alpha_.b, b = beta_.w * z + beta_.b;
  std::array<double, 3> out;
  for (int i = 0; i < 3; ++i) {
    const double p = 1.0 + softplus(a[i]) + 1e-6, q = 1.0 + softplus(b[i]) + 1e-6;
    out[i] = p / (p + q);
  }
  return out;
}

}  // namespace navrl_go2
