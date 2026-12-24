"""CPU tensor bridge to a batch of independent AirSim FastPhysicsEngine instances."""
import ctypes as ct
from pathlib import Path
from weakref import finalize
import torch

LIB = Path(__file__).resolve().parents[1] / "build/airlib.so"


class Fleet:
    def __init__(self, n, highspeed=False):
        self.lib = lib = ct.CDLL(str(LIB))
        lib.create_fleet.argtypes = [ct.c_int, ct.c_int]
        lib.create_fleet.restype = ct.c_void_p
        lib.free_fleet.argtypes = [ct.c_void_p]
        lib.free_fleet.restype = None
        lib.step_fleet.argtypes = [ct.c_void_p] * 5
        lib.step_fleet.restype = ct.c_int
        self.highspeed = bool(highspeed)
        self.ptr = lib.create_fleet(n, int(self.highspeed))
        if not self.ptr:
            raise MemoryError("AirLib fleet")
        self.close = finalize(self, lib.free_fleet, self.ptr)
        self.pending = torch.ones(n, dtype=torch.bool)

    def step(self, u, action, wind):
        n = len(self.pending)
        state = torch.cat([u.pos, u.vel, u.rate, u.rot.flatten(1), u.thrust[:, None]], 1)
        inputs = torch.cat([action, wind[:, None], u.drag[:, None]], 1)
        mass = u.mass_ratio.contiguous()
        for t, shape in ((state, (n, 19)), (inputs, (n, 6)), (mass, (n,))):
            if (t.device.type != "cpu" or t.dtype != torch.float32 or
                    t.shape != shape or not t.is_contiguous() or not self.close.alive):
                raise ValueError("AirLib requires contiguous CPU float32 batches")
        error = self.lib.step_fleet(self.ptr, state.data_ptr(), inputs.data_ptr(),
                                    mass.data_ptr(), self.pending.data_ptr())
        if error:
            raise FloatingPointError(f"AirLib failed on lane {error-1}")
        self.pending.zero_()
        u.pos, u.vel, u.rate = state[:, :3], state[:, 3:6], state[:, 6:9]
        u.rot, u.thrust = state[:, 9:18].view(n, 3, 3), state[:, 18]


class FixedWingFleet:
    """Bridge to the AirLib fixed-wing batch (Batch29)."""

    def __init__(self, n):
        self.lib = lib = ct.CDLL(str(LIB))
        lib.create_fixedwing_fleet.argtypes = [ct.c_int]
        lib.create_fixedwing_fleet.restype = ct.c_void_p
        lib.free_fixedwing_fleet.argtypes = [ct.c_void_p]
        lib.free_fixedwing_fleet.restype = None
        lib.step_fixedwing_fleet.argtypes = [ct.c_void_p] * 5
        lib.step_fixedwing_fleet.restype = ct.c_int
        self.ptr = lib.create_fixedwing_fleet(n)
        if not self.ptr:
            raise MemoryError("AirLib fixed-wing fleet")
        self.close = finalize(self, lib.free_fixedwing_fleet, self.ptr)
        self.pending = torch.ones(n, dtype=torch.bool)

    def step(self, u, action, wind):
        n = len(self.pending)
        state = torch.cat([u.pos, u.vel, u.rate, u.rot.flatten(1), u.thrust[:, None]], 1)
        inputs = torch.cat([action, wind[:, None], u.drag[:, None]], 1)
        mass = u.mass_ratio.contiguous()
        for t, shape in ((state, (n, 19)), (inputs, (n, 6)), (mass, (n,))):
            if (t.device.type != "cpu" or t.dtype != torch.float32 or
                    t.shape != shape or not t.is_contiguous() or not self.close.alive):
                raise ValueError("AirLib requires contiguous CPU float32 batches")
        error = self.lib.step_fixedwing_fleet(self.ptr, state.data_ptr(), inputs.data_ptr(),
                                              mass.data_ptr(), self.pending.data_ptr())
        if error:
            raise FloatingPointError(f"AirLib fixed-wing failed on lane {error-1}")
        self.pending.zero_()
        u.pos, u.vel, u.rate = state[:, :3], state[:, 3:6], state[:, 6:9]
        u.rot, u.thrust = state[:, 9:18].view(n, 3, 3), state[:, 18]
