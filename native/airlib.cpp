// AirSim AirLib headless X quad. Single-threaded: ClockFactory is process-global.
// Frame geometry follows AirLib MultiRotorParams::setupFrameGenericQuad.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include "physics/FastPhysicsEngine.hpp"
#include "vehicles/multirotor/RotorActuator.hpp"

using namespace msr::airlib;
using Rows = Eigen::Matrix<float,3,3,Eigen::RowMajor>;
using Vec = Eigen::Map<Vector3r>;
using Input = Eigen::Map<const Vector3r>;

struct Quad final : PhysicsBody {
    Kinematics kin;
    Environment env;
    FastPhysicsEngine engine{false};
    std::shared_ptr<SteppableClock> timer = std::make_shared<SteppableClock>(.001, 1000000000);
    RotorParams spec;
    std::array<RotorActuator,4> motor;
    std::array<PhysicsBodyVertex,6> face;
    Eigen::Matrix4f mix;
    float thrust_limit;
    Eigen::Vector3d world;
    bool high_speed;
    Vector3r box;

    float getRestitution() const override { return 0; }
    float getFriction() const override { return 0; }
    uint wrenchVertexCount() const override { return 4; }
    uint dragVertexCount() const override { return 6; }
    PhysicsBodyVertex& getWrenchVertex(uint i) override { return motor[i]; }
    const PhysicsBodyVertex& getWrenchVertex(uint i) const override { return motor[i]; }
    PhysicsBodyVertex& getDragVertex(uint i) override { return face[i]; }
    const PhysicsBodyVertex& getDragVertex(uint i) const override { return face[i]; }

    // state = position, velocity, body rates, row-major body-to-NED, thrust
    Quad(const float* s, float mass, bool highspeed = false) : high_speed(highspeed) {
        ClockFactory::get(timer);
        auto k = Kinematics::State::zero();
        world = Input(s).cast<double>();
        k.twist.linear = Input(s+3);
        k.twist.angular = Input(s+6);
        k.pose.orientation = Quaternionr(Eigen::Map<const Rows>(s+9)).normalized();
        kin.initialize(k);
        kin.reset();
        env.initialize(Environment::State(world.cast<float>(), GeoPoint(47.64,-122.14,0)));
        if (high_speed) {
            // 6 cm-high 20 cm props at 12 kRPM: T/W ~3.5 and a much lower
            // frontal area than the F450. The Python high-speed airframe uses
            // the matching drag coefficient and thrust curve.
            spec.max_rpm = 12000.f;
            spec.propeller_diameter = .20f;
            spec.propeller_height = .006f;
        }
        spec.calculateMaxThrust();
        box = high_speed ? Vector3r(.18f,.12f,.03f) : Vector3r(.18f,.11f,.04f);
        const float arm = high_speed ? .20f : .2275f;
        const float a = arm/std::sqrt(2.f);
        const float motor_mass = high_speed ? .04f : .055f;
        Matrix3x3r inertia = Matrix3x3r::Zero();
        Eigen::Matrix4f allocation;
        for (int i=0;i<4;++i) {
            float x = (i&1) ? -a : a, y = (i&2) ? -a : a;
            int dir = x*y>0 ? -1 : 1;
            Vector3r r(x,y,.025f);
            motor[i].initialize(r,-Vector3r::UnitZ(),RotorTurningDirection(dir),spec,&env,i);
            allocation.col(i) << 1,-y,x,-dir*spec.max_torque/spec.max_thrust;
            for(int j=0;j<3;++j) inertia(j,j) += motor_mass*(r.squaredNorm()-r[j]*r[j]);
        }
        mix = allocation.inverse();
        for(int j=0;j<3;++j) {
            inertia(j,j) += (mass-4*motor_mass)*(box.squaredNorm()-box[j]*box[j])/12;
            for(int side=0;side<2;++side) {
                Vector3r n = (2*side-1)*Vector3r::Unit(j);
                face[2*j+side].initialize(n*box[j]*.5f,n);
            }
        }
        PhysicsBody::initialize(mass,inertia,&kin,&env);
        reset();
        engine.insert(this);
        engine.reset();
        refresh();
        // Pre-spin rotors without advancing the launch pose or velocity.
        for(auto& m:motor) m.setControlSignal(s[18]/(4*thrust_limit));
        for(int i=0;i<100;++i) {
            timer->step();
            for(auto& m:motor) m.update();
        }
        last_kinematics_time = timer->nowNanos();
    }

    void refresh() {
        env.setPosition(world.cast<float>());
        env.update();
        thrust_limit = spec.max_thrust*env.getState().air_density/EarthUtils::getAirDensity(0.f);
    }

    // inputs = normalized collective, p,q,r (rad/s), wind y (m/s), drag index
    void advance(const float* u, float* s) {
        ClockFactory::get(timer);
        refresh();
        engine.setWind(Vector3r(0,u[4],0));
        // GenericQuad frontal areas, scaled relative to the Batch21 nominal 0.10.
        float d = spec.propeller_diameter;
        for(int i=0;i<6;++i) {
            float area;
            if (high_speed) {
                // High-speed model: streamlined/ducted rotor discs.  The
                // exposed-disc vertical area would be unphysical at 70 m/s;
                // x/y include the rotor side projection, z is body-like.
                area = (i<2 ? .01868f : i<4 ? .02048f : .01868f);
            } else {
                area = (i<2 ? box[1]*box[2] : i<4 ? box[0]*box[2] : box[0]*box[1])
                     + 4*M_PIf*d*(i<4 ? spec.propeller_height : d);
            }
            face[i].setDragFactor(.5f*.325f*area*u[5]/.1f);
        }
        // Hover-centred collective spans zero to rated thrust. Rate feedback
        // requests body torque. RotorActuator clips each motor independently.
        // Preserve Batch21's small-signal slope while allowing rotor saturation.
        float collective;
        if (high_speed) {
            // Linear collective matching follow/capture.py: hover + 24.525 a0.
            collective = std::clamp(9.81f + 24.525f * u[0], 0.f, 4.f * thrust_limit);
        } else {
            float span = u[0]<0 ? 9.81f : 4*thrust_limit-9.81f;
            collective = 9.81f + u[0]*(3.f + (span-3.f)*u[0]*u[0]);
        }
        const float rate_scale = high_speed ? 6.f : 1.f;
        const float rate_gain = high_speed ? 25.f : 16.f;
        for(int j=0;j<20;++j) {
            const auto& w = kin.getState().twist.angular;
            Eigen::Vector4f demand;
            demand << collective, getInertia()*(Input(u+1)*rate_scale - w)*rate_gain;
            Eigen::Vector4f pwm = mix*demand/thrust_limit;
            for(int i=0;i<4;++i) motor[i].setControlSignal(pwm[i]);
            timer->step();
            update();
            engine.update();
        }
        const auto& k = kin.getState();
        // Integrate locally so sub-millimetre steps survive kilometre offsets.
        world += k.pose.position.cast<double>();
        Vec(s+0) = world.cast<float>();
        auto pose = k.pose;
        pose.position.setZero();
        kin.setPose(pose);
        Vec(s+3) = k.twist.linear;
        Vec(s+6) = k.twist.angular;
        Eigen::Map<Rows>(s+9) = k.pose.orientation.toRotationMatrix();
        s[18] = 0;
        for(auto& m:motor) s[18] -= m.getWrench().force.z();
    }
};

struct Fleet {
    std::vector<std::unique_ptr<Quad>> bodies;
    bool high_speed;
    Fleet(int n, bool highspeed) : bodies(n), high_speed(highspeed) {}
};
extern "C" {
Fleet* create_fleet(int n, int highspeed) noexcept {
    try { return new Fleet(n, highspeed != 0); } catch(...) { return nullptr; }
}
void free_fleet(Fleet* f) { delete f; }
int step_fleet(Fleet* f, float* state, const float* inputs, const float* mass,
               const unsigned char* reset_mask) noexcept {
    for(size_t i=0;i<f->bodies.size();++i) {
        try {
            auto& q = f->bodies[i];
            if(reset_mask[i]) q = std::make_unique<Quad>(state+19*i,mass[i],f->high_speed);
            q->advance(inputs+6*i,state+19*i);
            for(int j=0;j<19;++j) if(!std::isfinite(state[19*i+j])) return i+1;
        } catch(...) { return i+1; }
    }
    return 0;
}
}
