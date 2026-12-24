// AirLib fixed-wing headless model. Single-threaded: ClockFactory is process-global.
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>
#include "physics/FastPhysicsEngine.hpp"

using namespace msr::airlib;
using Rows = Eigen::Matrix<float,3,3,Eigen::RowMajor>;
using Vec = Eigen::Map<Vector3r>;
using Input = Eigen::Map<const Vector3r>;

// ---------------------------------------------------------------------------
// High-speed fixed-wing model for Batch29.
//
// The body is integrated by AirLib FastPhysicsEngine.  A single custom aero
// vertex supplies thrust, wing lift/drag and pitch/roll/yaw rate-loop torques;
// the actuator command is [throttle, roll rate, pitch rate, yaw rate].
// ---------------------------------------------------------------------------
struct FixedWing;

struct FixedWing final : PhysicsBody {
    struct Aero final : PhysicsBodyVertex {
        FixedWing* wing = nullptr;
        void setWrench(Wrench& w) override;
    };

    Kinematics kin;
    Environment env;
    FastPhysicsEngine engine{false};
    std::shared_ptr<SteppableClock> timer = std::make_shared<SteppableClock>(.001, 1000000000);
    Aero aero;
    Eigen::Vector3d world;
    Vector3r wind{0.f, 0.f, 0.f};
    Vector3r rate_cmd{0.f, 0.f, 0.f};
    float throttle = 0.f;
    float max_thrust = 19.62f;   // T/W = 2.0 for 1 kg
    float rate_gain = 20.f;
    float rate_scale = 4.f;
    float wing_area = .02f;
    float aspect_ratio = 5.f;
    float cl0 = .05f;
    float cl_alpha = 3.5f;
    float cl_max = 1.2f;
    float cd0 = .025f;
    float oswald = .8f;
    float stall_alpha = .30f;

    float getRestitution() const override { return 0; }
    float getFriction() const override { return 0; }
    uint wrenchVertexCount() const override { return 1; }
    uint dragVertexCount() const override { return 0; }
    PhysicsBodyVertex& getWrenchVertex(uint) override { return aero; }
    const PhysicsBodyVertex& getWrenchVertex(uint) const override { return aero; }
    PhysicsBodyVertex& getDragVertex(uint) override { return aero; }
    const PhysicsBodyVertex& getDragVertex(uint) const override { return aero; }

    FixedWing(const float* s, float mass) {
        ClockFactory::get(timer);
        auto k = Kinematics::State::zero();
        world = Input(s).cast<double>();
        k.twist.linear = Input(s+3);
        k.twist.angular = Input(s+6);
        k.pose.orientation = Quaternionr(Eigen::Map<const Rows>(s+9)).normalized();
        kin.initialize(k);
        kin.reset();
        env.initialize(Environment::State(world.cast<float>(), GeoPoint(47.64, -122.14, 0)));
        aero.wing = this;
        aero.initialize(Vector3r::Zero(), Vector3r::Zero(), 0);
        Matrix3x3r inertia = Matrix3x3r::Zero();
        inertia(0, 0) = .02f;
        inertia(1, 1) = .02f;
        inertia(2, 2) = .04f;
        PhysicsBody::initialize(mass, inertia, &kin, &env);
        reset();
        engine.insert(this);
        engine.reset();
        refresh();
        last_kinematics_time = timer->nowNanos();
    }

    void refresh() {
        env.setPosition(world.cast<float>());
        env.update();
    }

    void aeroWrench(Wrench& w) {
        const auto& state = kin.getState();
        Matrix3x3r r = state.pose.orientation.toRotationMatrix();
        Vector3r v_world = state.twist.linear - wind;
        Vector3r vb = r.transpose() * v_world;
        float speed = vb.norm();
        Vector3r force = Vector3r::Zero();
        if (speed > 0.5f) {
            float alpha = std::atan2(vb.z(), vb.x());
            float cl = cl0 + cl_alpha * alpha;
            cl = std::clamp(cl, -cl_max, cl_max);
            if (std::abs(alpha) > stall_alpha) {
                cl *= std::max(0.f, 1.f - (std::abs(alpha) - stall_alpha) / stall_alpha);
            }
            float cd = cd0 + cl * cl / (M_PIf * aspect_ratio * oswald);
            float q = 0.5f * env.getState().air_density * speed * speed * wing_area;
            Vector3r vhat = vb / speed;
            Vector3r lift_dir = Vector3r(0.f, 1.f, 0.f).cross(vhat);
            if (lift_dir.norm() > 1e-6f) lift_dir.normalize();
            force += lift_dir * (q * cl);
            force -= vhat * (q * cd);
        }
        force += Vector3r(1.f, 0.f, 0.f) * (throttle * max_thrust);
        w.force = force;
        Vector3r wrate = state.twist.angular;
        w.torque = getInertia() * ((rate_cmd - wrate) * rate_gain);
    }

    void advance(const float* u, float* s) {
        ClockFactory::get(timer);
        refresh();
        engine.setWind(wind);
        throttle = std::clamp(0.5f * (u[0] + 1.f), 0.f, 1.f);
        rate_cmd = Input(u+1) * rate_scale;
        for (int j = 0; j < 20; ++j) {
            aero.update();
            timer->step();
            update();
            engine.update();
        }
        const auto& k = kin.getState();
        world += k.pose.position.cast<double>();
        Vec(s+0) = world.cast<float>();
        auto pose = k.pose;
        pose.position.setZero();
        kin.setPose(pose);
        Vec(s+3) = k.twist.linear;
        Vec(s+6) = k.twist.angular;
        Eigen::Map<Rows>(s+9) = k.pose.orientation.toRotationMatrix();
        s[18] = throttle * max_thrust;
    }
};

void FixedWing::Aero::setWrench(Wrench& w) {
    wing->aeroWrench(w);
}

struct FixedWingFleet {
    std::vector<std::unique_ptr<FixedWing>> bodies;
    explicit FixedWingFleet(int n) : bodies(n) {}
};

extern "C" {
FixedWingFleet* create_fixedwing_fleet(int n) noexcept {
    try { return new FixedWingFleet(n); } catch (...) { return nullptr; }
}
void free_fixedwing_fleet(FixedWingFleet* f) { delete f; }
int step_fixedwing_fleet(FixedWingFleet* f, float* state, const float* inputs,
                         const float* mass, const unsigned char* reset_mask) noexcept {
    for (size_t i = 0; i < f->bodies.size(); ++i) {
        try {
            auto& body = f->bodies[i];
            if (reset_mask[i]) body = std::make_unique<FixedWing>(state + 19 * i, mass[i]);
            // u[4] is lateral wind; fixed-wing shares the same bridge layout.
            body->wind = Vector3r(0.f, inputs[6 * i + 4], 0.f);
            body->advance(inputs + 6 * i, state + 19 * i);
            for (int j = 0; j < 19; ++j)
                if (!std::isfinite(state[19 * i + j])) return i + 1;
        } catch (...) { return i + 1; }
    }
    return 0;
}
}
