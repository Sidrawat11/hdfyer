"""vastrun: rent a Vast.ai GPU, run one job on it, bring the results home, and always destroy it.

    import vastrun
    vastrun.vast      # the helpers (offers, rent, ssh, find_python, install_packages, start_detached, destroy)
    vastrun.Job       # what a job declares; vastrun.run(job, args, out) does the rest
    vastrun.skips     # the global skip list (~/.config/vastrun/skip_machines.json)

See README.md for how to write a job and the rules the runner follows.
"""
from . import plan, skips, vast
from .runner import BadHost, Job, Stop, add_arguments, run

__version__ = "0.1.0"
__all__ = ["BadHost", "Job", "Stop", "add_arguments", "plan", "run", "skips", "vast"]
