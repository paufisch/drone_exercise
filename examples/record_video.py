"""Record a figure-eight flight or a race with the belief drawn into the scene, e.g. for slides.

    uv run python examples/record_video.py --feedback ekf --out ekf.mp4 [--all] [--follow]
    uv run python examples/record_video.py --course race --follow --out race.mp4

Writes an mp4 (H.264, via imageio-ffmpeg) and a still of the last frame next to it. The filter
given by --feedback flies the drone and is drawn; --all draws every filter. A card in the corner
shows the errors of all filters and the legend (--no-legend leaves it out); --no-target hides
the reference.
"""

import argparse
import warnings
from pathlib import Path

import imageio
import numpy as np

import dronelab as dl
from dronelab.viewer import Recorder, SceneDrawer, status_card

# imageio starts ffmpeg as a subprocess (fork + exec), which is safe despite JAX's warning
warnings.filterwarnings("ignore", message=r"os\.fork\(\) was called", category=RuntimeWarning)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feedback", default="kf", choices=[*dl.flights.BUILTIN, "truth"])
    parser.add_argument("--out", default="flight.mp4")
    parser.add_argument("--duration", type=float, default=14.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--all", action="store_true", help="draw every filter")
    parser.add_argument("--follow", action="store_true", help="camera follows the drone")
    parser.add_argument("--no-legend", action="store_true", help="no status and legend card")
    parser.add_argument("--no-target", action="store_true", help="do not draw the reference")
    parser.add_argument("--course", default="figure8", choices=["figure8", "race"],
                        help="figure-eight, or race laps through gates with an upside-down loop")
    parser.add_argument("--range-std", type=float, default=0.05)
    args = parser.parse_args()

    drone = dl.DroneSim(ctrl_freq=100)
    dt = drone.dt
    sensors = [dl.IMU(), dl.Attitude(), dl.GPS(rate=10), dl.Ranges(std=args.range_std)]
    estimators = dl.flights.builtin_filters(dt, range_std=args.range_std)
    takeoff = dl.Hover((0, 0, 1.0))
    if args.course == "race":
        course = dl.RaceCourse(t0=2.5, start=takeoff(2.5))
    else:
        course = dl.Figure8(center=(0, 0, 1.0), t0=2.5)
    reference = lambda t: takeoff(t) if t < 2.5 else course(t)  # noqa: E731
    loop = dl.ClosedLoop(drone, sensors, estimators, dl.PositionController(drone), reference,
                         feedback=args.feedback)

    drawer = SceneDrawer(loop)
    drawer.show_all = args.all
    drawer.show_reference = not args.no_target
    drawer.course = course
    width, height = map(int, args.size.split("x"))
    rec = Recorder(loop, width, height, decorate=drawer)
    rec.cam.lookat[:], rec.cam.distance = (0.0, 0.0, 0.8), 3.2
    if args.course == "race" and not args.follow:  # the whole room
        rec.cam.lookat[:], rec.cam.distance = (0.0, 0.0, 1.2), 6.0

    steps_per_frame = round(drone.ctrl_freq / args.fps)
    out = Path(args.out)
    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8) as video:
        for k in range(round(args.duration * drone.ctrl_freq)):
            loop.step()
            drawer.record()
            if k % steps_per_frame == 0:
                if args.follow:
                    rec.cam.lookat[:] += 0.15 * (loop.state.pos - rec.cam.lookat)
                if not args.no_legend:
                    card = status_card(loop, drawer, f"{loop.t:4.1f} s", scale=1.15 * height / 720)
                    rec.overlay.set("status", card, "bottom-right")
                frame = rec.frame()
                video.append_data(frame)
    imageio.imwrite(out.with_suffix(".png"), frame)
    rec.close()
    r = loop.results()
    rmse = np.sqrt(np.mean(np.sum((r[f"{args.feedback}/pos"] - r["pos"]) ** 2, axis=1))) \
        if args.feedback != "truth" else 0.0
    print(f"wrote {out} and {out.with_suffix('.png')} ({args.feedback} RMSE {100 * rmse:.1f} cm)")


if __name__ == "__main__":
    main()
