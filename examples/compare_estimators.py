"""Fly a figure-eight without a window and compare the built-in estimators.

    uv run python examples/compare_estimators.py [--feedback kf] [--plot]

All filters run side by side on the same sensor readings; the one given by --feedback steers
the drone. Prints the position RMSE and the mean predicted standard deviation of each filter
(a consistent filter has the two of similar size). To add a filter of your own, see
examples/my_filter.py.
"""

import argparse
import time

import dronelab as dl


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feedback", default="kf", choices=[*dl.flights.BUILTIN, "truth"])
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dl.test_flight(compare=dl.flights.BUILTIN, feedback=args.feedback, duration=args.duration,
                   plot=args.plot)
    wall = time.perf_counter() - t0
    print(f"{args.duration:g} s of flight in {wall:.1f} s wall time ({args.duration / wall:.1f}x real time)")


if __name__ == "__main__":
    main()
