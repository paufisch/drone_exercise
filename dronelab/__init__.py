"""dronelab: a Crazyflie quadcopter as a running example for filtering, control and RL.

Thin layer on the Crazyflow simulator (github.com/learnsyslab/crazyflow):

    sensors -> estimator -> belief -> controller -> attitude command -> Crazyflow

Every stage is a small object with a documented interface, so estimators and controllers
can be swapped and compared. `python -m dronelab.fly` opens an interactive window to fly the
drone by keyboard.
"""

import os
import sys

# Crazyflow uses scipy's array API support, which must be enabled before scipy is imported: scipy
# reads the switch once, and without it the simulator fails deep inside JAX.
_scipy_switch = sys.modules.get("scipy._lib._array_api_override")
if _scipy_switch is not None and not getattr(_scipy_switch, "SCIPY_ARRAY_API", True):
    raise ImportError("import dronelab before scipy: dronelab switches on scipy's array API support, "
                      "which the simulator needs, and scipy reads that switch when it is first imported")
os.environ.setdefault("SCIPY_ARRAY_API", "1")

from dronelab.controllers import PositionController
from dronelab.core import Belief, DroneSim, Reference, State
from dronelab.estimators import SimpleFilter
from dronelab.flights import fly_with, test_flight
from dronelab.loop import ClosedLoop
from dronelab.references import Figure8, Hover, RaceCourse, StickPilot
from dronelab.sensors import GPS, IMU, Attitude, Ranges

__all__ = [
    "GPS",
    "IMU",
    "Attitude",
    "Belief",
    "ClosedLoop",
    "DroneSim",
    "Figure8",
    "Hover",
    "PositionController",
    "RaceCourse",
    "Ranges",
    "Reference",
    "SimpleFilter",
    "State",
    "StickPilot",
    "fly_with",
    "test_flight",
]
