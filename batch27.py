"""Two-pole target velocity filtering on a fresh paired camera stress set."""
from batch26 import setup as base_setup
from filter_trials import execute

SEEDS = (427101, 427102)
TAU = {"preview":0., "smooth30":.03, "smooth60":.06}


def setup(name, sigma):
    c = base_setup("preview",sigma)
    c["long_range"]["seeds"] = list(SEEDS)
    c["speed_plan"] = {name:c["speed_plan"]["preview"]}
    c["control"]["velocity_tau"] = TAU[name]
    if TAU[name]:
        c["control"]["accel_tau"] = .04
    return c


if __name__ == "__main__":
    execute(tuple(TAU),SEEDS,setup,"runs/b27","batch27.py")
