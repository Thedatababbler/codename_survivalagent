"""Stands in for upstream ``agents/verification.py`` on the agent side (docs/AGENTWORLD.md section 5).

The upstream module loads the task checkers. On the agent side there is no checker: the runner asks the relay, which
has the trajectory checked in the sealed scoring sandbox (``aw_runner.SurvivalRunner._check_task_success_early``).
``run.py`` imports this name; calling it is an error.
"""


def verify_trajectory(trajectory, task_path=None):
    raise RuntimeError("no checker on the agent side: the early-stop check is made by the driver in the sealed sandbox")
