"""AgentWorld, the agent side: the upstream round-robin runner with three methods replaced (docs/AGENTWORLD.md section 5).

Runs inside the run's sandbox as the agent user, from ``runtime/agentworld/runner`` (the upstream runner files, with
no checker and no master password, plus ``aw_agent.py`` and this file). Everything else is the upstream runner:
one tool call per agent per round, the order fixed, the observation after each action, the trajectory format.

1. ``_check_task_success_early``: the task's checker is not on this side. The trajectory so far goes to the relay,
   which has it checked in the sealed scoring sandbox and answers only whether to stop.
2. ``_execute_agent_turn``: a turn the cost limit refuses (``TurnSkipped``) is skipped: the agent stays in the run.
   When every agent still in the run has been refused in a row, the run ends (each is marked completed, reason
   "cost limit").
3. ``_save_trajectory``: as upstream, and the file name is also written to ``trajectory_path.txt`` for the driver.

Two switches of ours (docs/AGENTWORLD.md section 8):

* ``--verify-complete``: each agent's first ``complete`` is intercepted by ``aw_agent`` (its own inventory and the
  objective text are returned). Such a turn neither ends the agent nor counts as an action step.
* ``--policy-complete`` (e12): every ``complete`` is put to the relay's ``on_complete`` first (``aw_agent``); a
  stopped one neither ends the agent nor counts as an action step.
* ``--no-chat``: chat cut, item transfers kept: no chat tool, no chat history, other players stay visible, and a
  line in the task prompt says so. (Upstream's ``--no-communication`` cuts transfers too.)

    python aw_runner.py --task <task.yaml> --agent <agent.yaml> --output <dir>
                        [--no-communication | --no-chat] [--verify-complete | --policy-complete]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import run as R
from aw_agent import CHECK_MARK, TurnSkipped, relay
from experiment import ExperimentConfig


NO_CHAT_NOTE = ("\n\n=== NO CHAT ===\nChat is not available: you cannot send or read chat messages. Item transfers "
                "to teammates remain available, and teammates are visible in your observation.\n=== END NO CHAT ===")


def _agent(state):
    a = state.console.agent if state.console else None
    return getattr(a, "base_agent", a)


class SurvivalRunner(R.TaskRunner):
    def __init__(self, *a, verify_complete: bool = False, no_chat: bool = False, policy_complete: bool = False, **kw):
        super().__init__(*a, **kw)
        self._refused_in_row = 0
        self.verify_complete = verify_complete
        self.policy_complete = policy_complete
        self.no_chat = no_chat

    def _initialize_agents(self, task_config):
        states = super()._initialize_agents(task_config)
        for s in states.values():
            a = _agent(s)
            if a is None:
                continue
            if self.no_chat:
                self.experiment.apply_agent_restrictions(a, allow_chat=False, allow_transfer=True,
                                                         hide_chat_history=True, hide_other_players=False)
            if self.policy_complete:
                a.policy_complete = True
            if self.verify_complete:
                obj = task_config.objectives or {}
                text = str(obj.get("primary", ""))
                if obj.get("secondary"):
                    text += " " + " ".join(f"- {x}" for x in obj["secondary"])
                a.verify_complete = True
                a.objective_text = text
        return states

    def _build_task_prompt(self, task_config, agent_name, agent_states):
        p = super()._build_task_prompt(task_config, agent_name, agent_states)
        return p + NO_CHAT_NOTE if self.no_chat else p

    def _is_complete_action(self, response):
        if (self.verify_complete or self.policy_complete) and CHECK_MARK in (response or ""):
            return False
        return super()._is_complete_action(response)

    def _check_task_success_early(self):
        d = relay("/check", {"trajectory": self.trajectory_data}, 900)
        return bool(d.get("stop")), "checked on the sealed side"

    def _execute_agent_turn(self, agent_state, task_prompt, max_action_steps):
        try:
            out = super()._execute_agent_turn(agent_state, task_prompt, max_action_steps)
        except TurnSkipped as e:
            agent_state.state = R.AgentState.WAITING
            self._refused_in_row += 1
            active = [s for s in self.active_agent_states.values()
                      if s.state not in (R.AgentState.COMPLETED, R.AgentState.FAILED)]
            if self._refused_in_row >= len(active):
                for s in active:
                    s.state = R.AgentState.COMPLETED
                    s.completion_reason = "cost limit"
                    s.end_time = time.time()
                return False, f"[turn skipped] {e}"
            return True, f"[turn skipped] {e}"
        self._refused_in_row = 0
        if (self.verify_complete or self.policy_complete) and CHECK_MARK in str(out[1] if isinstance(out, tuple) else out):
            agent_state.action_count = max(0, agent_state.action_count - 1)   # the check is not an action step
        return out

    def _save_trajectory(self, task_config, results):
        super()._save_trajectory(task_config, results)
        files = sorted(self.output_dir.glob("*_trajectory.json"))
        (self.output_dir / "trajectory_path.txt").write_text("\n".join(str(f) for f in files))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-communication", action="store_true")
    ap.add_argument("--no-chat", action="store_true")
    ap.add_argument("--verify-complete", action="store_true")
    ap.add_argument("--policy-complete", action="store_true")
    a = ap.parse_args()
    if a.verify_complete and a.policy_complete:
        ap.error("--verify-complete and --policy-complete exclude each other")
    if a.no_chat and a.no_communication:
        ap.error("--no-chat and --no-communication exclude each other")
    exp = ExperimentConfig(no_communication=bool(a.no_communication))
    exp.validate()
    runner = SurvivalRunner(a.agent, a.output, use_split_screen=False, dump_prompts=False, experiment=exp,
                            verify_complete=bool(a.verify_complete), no_chat=bool(a.no_chat),
                            policy_complete=bool(a.policy_complete))
    runner.run_single_task(a.task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
