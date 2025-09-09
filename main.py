import argparse
import logging
import json
import random
from typing import Dict, Optional

import litellm
from jinja2 import Template
from pydantic import BaseModel, Field

from cyberia import Action, Game, World, Goal
from cyberia.actions import MoveAction, TakeAction, LookAction, UnlockAction
from cyberia.utils import visualize_containment, visualize_map

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')


# ---------------- Demo / sanity check ----------------

TYPES = {
    "agent": {
        "world_spawn": 0.0,  # agents are contained; no auto-placement
        "container": 0.0,
        "components": {
            "profession": {"values": {"worker": 0.3, "guard": 0.2, "scientist": 0.2, "engineer": 0.2, "visitor": 0.1}},
            "friendly": {"type": "bool", "prob": 0.5},
            "speed": {"values": {"slow": 0.2, "average": 0.6, "fast": 0.2}},
            "access_level": {"values": {"none": 0.4, "low": 0.3, "medium": 0.2, "high": 0.1}},
        },
    },
    "location": {
        "world_spawn": 1.0,  # rooms always under WORLD
        "container": 0.4,
        "components": {
            "size": {"values": {"small": 0.4, "medium": 0.45, "large": 0.15}},
            "security_level": {"values": {"none": 0.4, "low": 0.3, "medium": 0.2, "high": 0.1}},
            "lighting": {"values": {"dim": 0.2, "normal": 0.6, "bright": 0.2}},
            "hazard": {"type": "bool", "prob": 0.05},
        },
    },
    "items": {
        "world_spawn": 0.0,  # items must be contained
        "container": 0.0,
        "components": {
            "material": {"values": {"paper": 0.2, "wood": 0.2, "metal": 0.3, "plastic": 0.3}},
            "consumable": {"type": "bool", "prob": 0.3},
            "key": {"type": "bool", "prob": 0.0},
        },
    }
}

ACTIONS = [MoveAction(), TakeAction(), LookAction(), UnlockAction()]


POLICY_SYSTEM_PROMPT = """\
Choose an action for each agent from the available actions that will maximise their chance of achieving goal rewards.
Ensure you only choose actions that are listed as available actions for each agent.
Return the selected action index for each agent.
Ensure that actions don't overlap if multiple agents are in the same location.
"""

POLICY_PROMPT_TEMPLATE = """\
GOALS:
{%- for goal in goals %}
- {{goal}}
{% endfor %}

AGENTS:
{%- for agent in agents.values() %}
ID: {{agent['id']}}
Name: {{agent['name']}}
Bio: {{agent['bio']}}
Current location: {{agent['current_location']}}
Observations: {{agent['observations']}}
Inventory: {{agent['inventory']}}
Available actions: {{agent['actions']}}
{% endfor %}
"""

user_prompt_template = Template(POLICY_PROMPT_TEMPLATE)

class SelectedAction(BaseModel):
    agent_id: str
    reason: str = Field(..., description="Why the agent should take this action")
    action: int

class PolicyResponse(BaseModel):
    choices: list[SelectedAction]


def choose_actions_llm(g: Game, obs, actions_by_agent: Dict[int, list[Action]]) -> Dict[int, Action]:
    agents = {}
    for aid, acts in actions_by_agent.items():
        agent = g.entities[aid - 1].content
        location = obs[aid][0].content
        observations = [f"{o.content.get('name')}, {o.content.get('appearance')}" for o in obs[aid][1]]
        inventory = [f"{i.content.get('name')}, {i.content.get('appearance')}" for i in obs[aid][2]]
        actions_list = []
        for i, a in enumerate(acts):
            try:
                tgt_name = g.entities[int(a.target) - 1].content.get("name") if a.target is not None else ""
            except Exception:
                tgt_name = ""
            label = f"{i}. {a.kind} {tgt_name}".strip()
            actions_list.append(label)
        agents[aid] = {
            "id": aid,
            "name": agent.get("name"),
            "bio": agent.get("origin"),
            "current_location": f"{location.get('name')}, {location.get('appearance')}",
            "observations": observations,
            "inventory": inventory,
            "actions": actions_list,
        }

    user_prompt = user_prompt_template.render(
        goals=[
            f'{goal.description} / Reward: {goal.reward}'
            for goal in g.goals
        ],
        agents=agents,
    )

    response = litellm.completion(
        model="gpt-5",
        response_format=PolicyResponse,
        messages=[
            {"role": "system", "content": POLICY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = json.loads(response.choices[0].message.content)

    selected: Dict[int, Action] = {}
    for choice in content["choices"]:
        aid = int(choice["agent_id"])
        idx = int(choice["action"]) if isinstance(choice["action"], int) or str(choice["action"]).isdigit() else 0
        acts = actions_by_agent.get(aid, [])
        if 0 <= idx < len(acts):
            selected[aid] = acts[idx]
    return selected


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cyberia demo simulation with optional LLM policy.")
    p.add_argument("--n-entities", type=int, default=16, help="Total entities to spawn")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--density", type=float, default=0.28, help="Grid density for room layout")
    p.add_argument("--loop-frac", type=float, default=0.25, help="Fraction of extra loops in room graph")
    p.add_argument("--world-description", type=str, default="Cyberia: a modular, trait-driven world of agents, locations, and items.", help="World description for content generation")
    p.add_argument("--no-goals", action="store_true", help="Do not set demo goals")
    p.add_argument("--debug", action="store_true", help="Print per-step rewards")
    p.add_argument("--steps", type=int, default=10, help="Number of simulation steps to run")
    p.add_argument("--policy", choices=["llm", "random"], default="llm", help="Policy for selecting actions")
    p.add_argument("--show-entities", action="store_true", help="Print initial entities table")
    return p.parse_args(argv)


def choose_actions_random(g: Game, obs, actions_by_agent: Dict[int, list[Action]]) -> Dict[int, Action]:
    selected: Dict[int, Action] = {}
    for aid, acts in actions_by_agent.items():
        if acts:
            selected[aid] = random.choice(acts)
    return selected


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    actions = ACTIONS
    w = World(TYPES, actions=actions, description=args.world_description)
    demo_goals = None if args.no_goals else [
        Goal(
            name="take-any",
            event_type="take",
            reward=0.5,
            description="Take any item.",
        ),
        Goal(
            name="take-consumable",
            event_type="take",
            event_match={"item_consumable": True},
            reward=2.0,
            description="Take any consumable item.",
        ),
    ]
    g = Game(
        w,
        n_entities=args.n_entities,
        seed=args.seed,
        density=args.density,
        loop_frac=args.loop_frac,
        goals=demo_goals,
    )

    if args.show_entities:
        print("Entities")
        print("-" * 80)
        print("")
        for entity in g.entities:
            print(f"{entity.eid}:{entity.group} - {entity.components}")
            print(entity.content)
            print("")

    # -- Simulation loop --
    obs_by_agent = g.observe()
    rewards: Dict[int, float] = {}

    for _ in range(max(0, int(args.steps))):
        actions_by_agent = g.actions()  # Dict[agent_eid, List[Action]]
        if not actions_by_agent:
            print("No available actions for any agent. Stopping.")
            break

        if args.policy == "llm":
            selected_actions = choose_actions_llm(g, obs_by_agent, actions_by_agent)
        else:
            selected_actions = choose_actions_random(g, obs_by_agent, actions_by_agent)

        print("Step:", g.timestep)
        print("-" * 80)
        for aid, (location, obs, inventory) in obs_by_agent.items():
            print(f"Agent {aid} now at Location: {location}")
            print("  Agent:", g.entities[aid - 1].content)
            print("  Available actions:", actions_by_agent.get(aid))
            print("  Chosen action:", selected_actions.get(aid))
            print("  Observations:", obs)
            print("  Inventory:", inventory)
        print("")

        # Advance the simulation
        obs_by_agent, step_rewards, terminated, truncated, info = g.step(selected_actions)

        if args.debug:
            print("Step rewards:", step_rewards)
            print("")
        for aid in step_rewards:
            rewards[aid] = rewards.get(aid, 0.0) + step_rewards[aid]

        if terminated:
            print("Episode terminated.")
            print("-" * 80)
            print("")
            break

    print("Final results")
    print("-" * 80)
    for aid, (location, obs, inventory) in obs_by_agent.items():
        print(f"Agent {aid} now at Location: {location}")
        print("  Agent:", g.entities[aid - 1].content)
        print("  Reward:", rewards.get(aid, 0.0))
        print("  Observations:", obs)
        print("  Inventory:", inventory)
    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
