# B34 sample visualizations

Source episode:

```text
config   configs/capture_fixedwing_b33.yaml
variant  b33_best
seed     429101
family   turns
profile  ideal
depth    150 m
camera   gimbal_servo
```

Summary: capture at 8.36 s, min range 0.924 m, max speed 123.6 m/s,
max specific-force load 6.12 g, max tilt 54.8 deg, target visible 100% of flight.

Artifacts:

- `trajectory3d.gif` / `trajectory3d.mp4` — full 3D trajectory and terminal relative view;
- `camera.gif` / `camera.mp4` — synthetic first-person camera projection;
- `camera_contact.png` — evenly spaced camera frames;
- `speed.png` — follower/target/desired speed and range;
- `load_factor.png` — total/normal/lateral load factor;
- `dashboard.png` — mission overview;
- `telemetry.csv`, `summary.json`.

Reproduce:

```bash
python visualize.py --config configs/capture_fixedwing_b33.yaml --variant b33_best \
  --seed 429101 --family turns --profile ideal --depth 150 \
  --out runs/b34_visuals/turns_ideal150
```

The camera frames are a **synthetic projection** from AirLib camera pose, focal length,
target size, gimbal angles and visibility; they are not Unreal/TurboPixel images.

## B35 / 25 cm sample

`visuals/b35_25cm/` is the same B35 25 cm geometry run:

```text
config   configs/capture_fixedwing_b35.yaml
variant  b33_best
seed     429101
family   turns
profile  ideal
depth    150 m
sphere   0.25 m
```

Summary: geometry capture at 8.26 s, min range 0.201 m,
max specific-force load 4.76 g, max tilt 48.5 deg, visible fraction 99.76%.
The 25 cm geometry entry happens at the end of the overtake; the camera can lose
the target at the capture instant. The 0.25 m capture sphere is rendered in the
3D relative view.

```bash
python visualize.py --config configs/capture_fixedwing_b35.yaml --variant b33_best \
  --seed 429101 --family turns --profile ideal --depth 150 \
  --out runs/b35_visuals/turns_ideal150_25cm
```
