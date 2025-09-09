import argparse
import sys
from typing import Dict, Optional
import shutil

from . import Action, Game, World, Goal
from .actions import MoveAction, TakeAction, LookAction, UnlockAction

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


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Play the cyberia RL environment in a simple text UI.")
    p.add_argument("--n-entities", type=int, default=12, help="Total entities to spawn")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--density", type=float, default=0.28, help="Grid density for room layout")
    p.add_argument("--loop-frac", type=float, default=0.25, help="Fraction of extra loops in room graph")
    p.add_argument("--no-goals", action="store_true", help="Do not set demo goals")
    p.add_argument("--debug", action="store_true", help="Print goals at start and per-step rewards")
    p.add_argument("--world-description", type=str, default="Cyberia: generated ECS world.", help="World description for content generation")
    return p.parse_args(argv)


BANNER = r"""
                          ^
                         ^ ^
                       ^   ^
                      ^ ^ ^ ^
                    ^       ^
                   ^ ^     ^ ^
                 ^   ^   ^   ^
                ^ ^ ^ ^ ^ ^ ^ ^
              ^               ^
             ^ ^             ^ ^
           ^   ^           ^   ^
          ^ ^ ^ ^         ^ ^ ^ ^
        ^       ^       ^       ^
       ^ ^     ^ ^     ^ ^     ^ ^
     ^   ^   ^   ^   ^   ^   ^   ^
    ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^

            ~* cyberia *~
      -- establishing link --
"""


def print_banner():
    cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    for line in BANNER.splitlines():
        if not line:
            print("")
        else:
            pad = max(0, (cols - len(line)) // 2)
            print(" " * pad + line)


def _content_field(e, key: str) -> Optional[str]:
    c = getattr(e, "content", None)
    if isinstance(c, dict):
        v = c.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _best_label(e) -> str:
    # Prefer generated name, then semantic components, then a useful fallback
    name = _content_field(e, "name")
    if name:
        return name
    # Choose any non-empty string component value as label
    for v in e.components.values():
        if isinstance(v, str) and v.strip():
            return v.strip()
    return e.group


def format_location(e) -> str:
    name = _best_label(e)
    appearance = _content_field(e, "appearance")
    if appearance:
        return f"{name} — {appearance}"
    return name


def format_entity(e) -> str:
    # Compact one-liner for lists (room contents, inventory)
    label = _best_label(e)
    return f"{e.eid}:{label} [{e.group}]"


def _natural_join(words):
    words = [w for w in (words or []) if isinstance(w, str) and w.strip()]
    if not words:
        return ""
    if len(words) == 1:
        return words[0]
    if len(words) == 2:
        return f"{words[0]} and {words[1]}"
    return ", ".join(words[:-1]) + f", and {words[-1]}"


def describe_room(entities) -> str:
    if not entities.any():  # numpy array semantics from observe()
        return "You see nothing of interest."
    names = [_best_label(e) for e in entities]
    listing = _natural_join(names)
    if listing:
        return f"You see {listing}."
    return "You see nothing of interest."


def describe_inventory(entities) -> str:
    if not entities.any():
        return "You're carrying nothing."
    names = [_best_label(e) for e in entities]
    listing = _natural_join(names)
    if listing:
        return f"You're carrying {listing}."
    return "You're carrying nothing."


def describe_entity_long(e) -> str:
    name = _best_label(e)
    appearance = _content_field(e, "appearance")
    origin = _content_field(e, "origin")
    if appearance and origin:
        return f"{name} — {appearance} (origin: {origin})"
    if appearance:
        return f"{name} — {appearance}"
    return name


def _label_for_eid(g: Game, eid: Optional[int]) -> str:
    ents = getattr(g, 'entities', [])
    if eid is None:
        return "?"
    try:
        if 1 <= int(eid) <= len(ents):
            return _best_label(ents[int(eid) - 1])
    except Exception:
        pass
    # Spacer before first game output
    print("")
    return str(eid)


def list_actions(g: Game, aid: int):
    acts = g.actions().get(aid, [])
    lines = []
    for i, a in enumerate(acts, 1):
        if a.kind == "move":
            lines.append(f"{i}) move to {_label_for_eid(g, int(a.target))}")
        elif a.kind == "take":
            lines.append(f"{i}) take {_label_for_eid(g, int(a.target))}")
        elif a.kind == "look":
            if a.target == aid:
                lines.append(f"{i}) look (here)")
            else:
                lines.append(f"{i}) look at {_label_for_eid(g, int(a.target))}")
        elif a.kind == "unlock":
            lines.append(f"{i}) unlock {_label_for_eid(g, int(a.target))} (needs key)")
        else:
            if a.target is not None:
                lines.append(f"{i}) {a.kind} {_label_for_eid(g, int(a.target))}")
            else:
                lines.append(f"{i}) {a.kind}")
    return acts, lines


def narrate_events(g: Game, aid: int, events: list) -> list[str]:
    lines: list[str] = []
    for evt in events:
        kind = evt.get("type")
        actor = int(evt.get("actor")) if isinstance(evt.get("actor"), int) else None
        you = (actor == aid)
        prefix = "You" if you else (f"Agent {actor}" if actor is not None else "Agent")
        if kind == "move":
            dest = evt.get("to")
            # Use only the destination name/label (no description)
            lines.append(f"{prefix} moved to {_label_for_eid(g, dest)}.")
        elif kind == "take":
            item = evt.get("item")
            lines.append(f"{prefix} take {_label_for_eid(g, item)}.")
        elif kind == "look":
            container = evt.get("container")
            if container is not None:
                # Detailed description of the inspected entity
                ent = None
                try:
                    if 1 <= int(container) <= len(getattr(g, 'entities', [])):
                        ent = g.entities[int(container) - 1]
                except Exception:
                    ent = None
                name = _label_for_eid(g, container)
                desc = _content_field(ent, "appearance") if ent is not None else None
                if desc:
                    lines.append(f"{prefix} look at {name}. {desc}")
                else:
                    lines.append(f"{prefix} look at {name}.")
            else:
                # Generic look around current location with description
                loc_eid = evt.get("location")
                ent = None
                try:
                    if loc_eid is not None and 1 <= int(loc_eid) <= len(getattr(g, 'entities', [])):
                        ent = g.entities[int(loc_eid) - 1]
                except Exception:
                    ent = None
                name = _label_for_eid(g, loc_eid)
                desc = _content_field(ent, "appearance") if ent is not None else None
                if desc:
                    lines.append(f"{prefix} look around {name}. {desc}")
                else:
                    lines.append(f"{prefix} look around {name}.")
        elif kind == "unlock":
            tgt = evt.get("target")
            if evt.get("unlocked") is True:
                lines.append(f"{prefix} unlock {_label_for_eid(g, tgt)}.")
            elif evt.get("reason"):
                reason = str(evt.get("reason")).replace("_", " ")
                lines.append(f"{prefix} can't unlock {_label_for_eid(g, tgt)} ({reason}).")
            else:
                lines.append(f"{prefix} try to unlock {_label_for_eid(g, tgt)}.")
        else:
            # Fallback to raw dict if unknown
            lines.append(f"{prefix} do {kind}: {evt}.")
    return lines


def parse_command(cmd: str, aid: int) -> Optional[Action]:
    parts = cmd.strip().split()
    if not parts:
        return None
    op = parts[0].lower()
    if op in ("q", "quit", "exit"):
        return Action(kind="__quit__", actor=aid)
    if op in ("h", "help"):
        return Action(kind="__help__", actor=aid)
    if op in ("m", "move") and len(parts) >= 2 and parts[1].isdigit():
        return Action(kind="move", target=int(parts[1]), actor=aid)
    if op in ("t", "take") and len(parts) >= 2 and parts[1].isdigit():
        return Action(kind="take", target=int(parts[1]), actor=aid)
    if op in ("l", "look"):
        if len(parts) >= 2 and parts[1].isdigit():
            return Action(kind="look", target=int(parts[1]), actor=aid)
        return Action(kind="look", target=aid, actor=aid)
    if op in ("u", "unlock") and len(parts) >= 2 and parts[1].isdigit():
        return Action(kind="unlock", target=int(parts[1]), actor=aid)
    if op.isdigit():
        # handled by index in main loop
        return Action(kind="__index__", target=int(op), actor=aid)
    return None


def setup_game(args: argparse.Namespace) -> Game:
    actions = [MoveAction(), TakeAction(), LookAction(), UnlockAction()]
    w = World(TYPES, actions=actions, description=args.world_description)
    demo_goals = None if args.no_goals else [
        Goal(name="take-any", event_type="take", reward=0.5, description="Take any item. Reward: 0.5"),
        Goal(name="take-consumable", event_type="take", event_match={"item_consumable": True}, reward=2.0, description="Take a consumable item. Reward: 2.0"),
    ]
    g = Game(w, n_entities=args.n_entities, seed=args.seed, density=args.density, loop_frac=args.loop_frac, goals=demo_goals)
    return g


def main(argv: Optional[list] = None) -> int:
    print_banner()
    args = parse_args(argv)
    g = setup_game(args)

    obs_by_agent = g.observe()
    if not obs_by_agent:
        print("No agents present. Exiting.")
        return 0
    aid = next(iter(obs_by_agent.keys()))

    # Show banner at startup
    print("Welcome to Cyberia (text UI)")
    print("Type 'help' for commands; 'q' to quit.")
    if args.debug and getattr(g, 'goals', None):
        print("Goals:")
        for goal in g.goals:
            et = goal.event_type or "any"
            em = goal.event_match or {}
            term = " (terminal)" if getattr(goal, 'terminal', False) else ""
            print(f"- {goal.name}: type={et} match={em} reward={goal.reward}{term}")
    # Introduce the player agent with generated name/description
    try:
        agent_ent = g.entities[int(aid) - 1]
        agent_name = _best_label(agent_ent)
        agent_desc = _content_field(agent_ent, "appearance")
        if agent_desc:
            print(f"You are {agent_name}. {agent_desc}")
        else:
            print(f"You are {agent_name}.")
    except Exception:
        pass
    while True:
        loc_ent, room_obs, inv_obs = obs_by_agent[aid]
        # Omit explicit location line; movement will be narrated after actions
        print(describe_room(room_obs))
        print(describe_inventory(inv_obs))
        acts, lines = list_actions(g, aid)
        if not acts:
            print("No available actions. Exiting.")
            break
        print("Actions:")
        for line in lines:
            print(line)
        cmd = input("> ").strip()
        act = parse_command(cmd, aid)
        chosen: Dict[int, Action] = {}
        if act is None:
            print("Unknown command. Use 'help' or enter an action number.")
            continue
        if act.kind == "__quit__":
            print("Goodbye!")
            break
        if act.kind == "__help__":
            print("Commands: m/move <eid>, t/take <eid>, l/look [eid], <index>, q to quit")
            continue
        if act.kind == "__index__":
            idx = int(act.target or 0)
            if 1 <= idx <= len(acts):
                chosen[aid] = acts[idx - 1]
            else:
                print("Invalid index.")
                continue
        else:
            # Use typed command; validate before stepping
            ctx = g.make_context(actor_eid=aid)
            if not g.world.validate(ctx, act):
                print("Illegal action.")
                continue
            chosen[aid] = act

        # Remember current step number for narration, then advance
        step_num = g.timestep
        obs_by_agent, rewards, terminated, truncated, info = g.step(chosen)
        evs = info.get("events", [])
        ev_lines = narrate_events(g, aid, evs)
        print("\nStep:", step_num)
        for ln in ev_lines:
            print(ln)
        # Visual separator between steps
        print("---")
        if args.debug and isinstance(rewards, dict) and rewards:
            # Show per-step rewards when debugging
            pretty = ", ".join(f"agent {k}: {v:.2f}" for k, v in rewards.items())
            print(f"Rewards: {pretty}")
        if terminated:
            print("Episode terminated.")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
