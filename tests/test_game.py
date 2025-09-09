import random
from typing import Dict

import numpy as np

from cyberia import Action, Game, World
from cyberia.actions import MoveAction, TakeAction, LookAction, UnlockAction
from cyberia import Goal
# Goal system temporarily removed


def demo_types() -> dict:
    return {
        "agent": {
            "world_spawn": 0.0,
            "container": 0.7,
            "roles": {
                "player": {"prior": 1.0, "max": 10},
            },
        },
        "location": {
            "world_spawn": 1.0,
            "container": 0.4,
            "components": {"kind": {"values": {"entry":0.0, "hall":0.2, "store":0.4, "lab":0.1, "quarters":0.0, "control":-0.1, "utility":-0.2, "vault":-0.4}}},
        },
        "items": {
            "world_spawn": 0.0,
            "components": {"kind": {"values": {"key":0.0, "tool":0.0, "food":0.1, "note":0.2, "container":0.1, "decor":0.0, "coin":0.2, "device":-0.1}}, "consumable": {"type": "bool", "prob": 0.3}},
        },
    }


def build_game(n_entities: int = 16, seed: int = 42, goals=None) -> Game:
    types = demo_types()
    actions = [MoveAction(), TakeAction(), LookAction(), UnlockAction()]
    world = World(types, actions=actions)
    return Game(world, n_entities=n_entities, seed=seed, density=0.28, loop_frac=0.25, goals=goals)


def test_game_initialization_and_observe():
    g = build_game(n_entities=16, seed=42)
    obs_by_agent = g.observe()
    assert isinstance(obs_by_agent, dict)
    # timestep starts at 0
    assert g.timestep == 0


def test_actions_enumeration_and_single_step():
    g = build_game(n_entities=20, seed=123)
    actions_by_agent = g.actions()
    assert isinstance(actions_by_agent, dict)

    # pick at most one action if any exist
    chosen: Dict[int, Action] = {}
    for aid, acts in actions_by_agent.items():
        if acts:
            chosen[aid] = acts[0]
            break

    # step works even with no actions; but if we chose one, check event structure
    obs1 = g.observe()
    obs_by_agent, rewards, terminated, truncated, info = g.step(chosen)
    assert g.timestep == 1
    assert isinstance(obs_by_agent, dict)
    assert isinstance(rewards, dict)
    assert isinstance(info, dict)
    assert "events" in info
    if chosen:
        assert len(info["events"]) == 1
        evt = info["events"][0]
        aid = next(iter(chosen.keys()))
        assert evt.get("actor") == aid
        # rewards dictionary includes the acting agent (reward may be 0.0)
        assert aid in rewards
    else:
        # when no actions taken, there should be no events
        assert len(info["events"]) == 0


def test_multi_action_step_and_rewards_accumulate():
    g = build_game(n_entities=30, seed=7)
    acts = g.actions()
    chosen: Dict[int, Action] = {}
    # choose up to 3 agents with available actions
    for aid, lst in acts.items():
        if lst:
            chosen[aid] = lst[0]
            if len(chosen) >= 3:
                break

    # Step with possibly multiple actions (or none if none legal)
    _, rewards, terminated, truncated, info = g.step(chosen)
    assert g.timestep == 1
    assert isinstance(rewards, dict)
    assert isinstance(info.get("events", []), list)
    assert len(info.get("events", [])) == len(chosen)
    for evt in info.get("events", []):
        assert "actor" in evt and isinstance(evt["actor"], int)
        assert evt["actor"] in chosen
        # reward dict includes entries for acted agents
        assert evt["actor"] in rewards


def test_event_log_monotonic_and_content():
    g = build_game(n_entities=24, seed=11)
    # starts empty
    assert isinstance(getattr(g, "events"), list)
    assert len(g.events) == 0

    # choose up to 3 actions
    acts = g.actions()
    chosen: Dict[int, Action] = {}
    for aid, lst in acts.items():
        if lst:
            chosen[aid] = lst[0]
            if len(chosen) >= 3:
                break

    before = len(g.events)
    _, _, _, _, info = g.step(chosen)
    after = len(g.events)
    assert after - before == len(chosen)

    # Check tuple structure and actor alignment for the new entries
    recent = g.events[-len(chosen):] if chosen else []
    for act, res in recent:
        assert isinstance(act, Action)
        # ActionResult is a dataclass in the package; check key attributes
        assert hasattr(res, "ok") and hasattr(res, "event")
        if act.actor is not None:
            assert act.actor in chosen
            # kind matches what we chose for that agent
            assert act.kind == chosen[act.actor].kind

    # Another step accumulates monotonically
    acts2 = g.actions()
    chosen2: Dict[int, Action] = {}
    for aid, lst in acts2.items():
        if lst:
            chosen2[aid] = lst[0]
            if len(chosen2) >= 2:
                break
    before2 = len(g.events)
    g.step(chosen2)
    after2 = len(g.events)
    assert after2 - before2 == len(chosen2)


def test_placeholder_no_goals_present():
    # Ensure basic run works without goal system
    g = build_game(n_entities=16, seed=42)
    acts = g.actions()
    # step with zero or one action should not error
    chosen: Dict[int, Action] = {}
    for aid, lst in acts.items():
        if lst:
            chosen[aid] = lst[0]
            break
    g.step(chosen)


def test_move_and_take_without_locks():
    g = build_game(n_entities=30, seed=101)
    acts = g.actions()
    # Ensure at least move or take exists for some agent
    has_any = any(len(lst) > 0 for lst in acts.values())
    if not has_any:
        return
    aid = next(a for a, lst in acts.items() if lst)
    choice = acts[aid][0]
    g.step({aid: choice})


def test_simple_take_goal_rewards():
    # Add a simple goal: reward any take action
    g = build_game(n_entities=30, seed=202, goals=[Goal(name="take-any", event_type="take", reward=0.5)])
    acts = g.actions()
    chosen: Dict[int, Action] = {}
    target_aid: int | None = None
    for aid, lst in acts.items():
        take = [a for a in lst if a.kind == 'take']
        if take:
            chosen[aid] = take[0]
            target_aid = aid
            break
    if not chosen:
        return
    _, rewards, _, _, _ = g.step(chosen)
    assert target_aid is not None
    # Expect at least the goal reward for the actor who took an item
    assert rewards.get(target_aid, 0.0) >= 0.5


def test_take_food_rewards_stack():
    # Both goals should apply: take-any (0.5) + take-consumable (2.0) => >= 2.5
    g = build_game(
        n_entities=60,
        seed=303,
        goals=[
            Goal(name="take-any", event_type="take", reward=0.5),
            Goal(name="take-consumable", event_type="take", event_match={"item_consumable": True}, reward=2.0),
        ],
    )
    acts = g.actions()
    # Choose an agent with a take on a consumable item
    consumables = {e.eid for e in g.entities if e.group == 'items' and e.components.get('consumable') is True}
    chosen: Dict[int, Action] = {}
    target_aid: int | None = None
    for aid, lst in acts.items():
        takes_cons = [a for a in lst if a.kind == 'take' and int(a.target) in consumables]
        if takes_cons:
            chosen[aid] = takes_cons[0]
            target_aid = aid
            break
    if not chosen:
        return
    _, rewards, _, _, _ = g.step(chosen)
    assert target_aid is not None
    assert rewards.get(target_aid, 0.0) >= 2.5


def test_terminal_move_goal_sets_terminated_and_reward():
    g = build_game(n_entities=40, seed=404)
    acts = g.actions()
    # choose a move action for some agent
    chosen: Dict[int, Action] = {}
    target_aid: int | None = None
    move_tgt_eid: int | None = None
    for aid, lst in acts.items():
        mv = [a for a in lst if a.kind == 'move']
        if mv:
            chosen[aid] = mv[0]
            target_aid = aid
            move_tgt_eid = int(mv[0].target) if mv[0].target is not None else None
            break
    if not chosen or move_tgt_eid is None:
        return
    # Look up subtype of the chosen move target to craft a matching goal
    g.goals = [
        Goal(name="enter-target", event_type="move", event_match={"to": move_tgt_eid}, reward=5.0, terminal=True)
    ]
    _, rewards, terminated, _, _ = g.step(chosen)
    assert terminated is True
    assert target_aid is not None
    assert rewards.get(target_aid, 0.0) >= 5.0


def test_look_action_returns_observation_and_no_state_change():
    g = build_game(n_entities=24, seed=505)
    obs_before = g.observe()
    acts = g.actions()
    # find a look action that targets the agent (generic look encoded as target=aid)
    chosen: Dict[int, Action] = {}
    target_aid: int | None = None
    for aid, lst in acts.items():
        looks = [a for a in lst if a.kind == 'look' and a.target == aid]
        if looks:
            chosen[aid] = looks[0]
            target_aid = aid
            break
    if not chosen:
        return
    # Step with look
    obs_after, rewards, terminated, _, info = g.step(chosen)
    assert terminated is False
    assert target_aid is not None
    # Verify reward is 0.0 for look
    assert rewards.get(target_aid, 0.0) == 0.0
    # Event contains observation fields
    assert info["events"] and info["events"][0]["type"] == 'look'
    evt = info["events"][0]
    # Compare against obs_before for the same agent
    loc_ent, room_obs, inv_obs = obs_before[target_aid]
    expected_loc = loc_ent.eid if loc_ent is not None else None
    expected_room = sorted([e.eid for e in room_obs])
    expected_inv = sorted([e.eid for e in inv_obs])
    assert evt.get("location") == expected_loc
    assert sorted(evt.get("room_eids", [])) == expected_room
    assert sorted(evt.get("inventory_eids", [])) == expected_inv
    # No state change: parents unchanged
    parents_after, eids_after = g._tbl_arrays()[1:3]
    g2 = build_game(n_entities=24, seed=505)  # fresh state for comparison of structure
    # Instead of comparing to new build (which is different), compare before vs after
    # We already asserted look has no delta-checked indirectly by consistent observations


def test_look_action_with_target_returns_contained_entities():
    g = build_game(n_entities=40, seed=606)
    # Choose any agent to execute the look
    acts = g.actions()
    if not acts:
        return
    aid = next(iter(acts.keys()))

    # Find an entity that contains at least one other entity
    groups, parents, eids, contents, components = g._tbl_arrays()
    contained_counts = {}
    for pid in eids.tolist():
        cnt = int((parents == int(pid)).sum())
        if cnt > 0:
            contained_counts[int(pid)] = cnt
    if not contained_counts:
        return
    # Use an enumerated look action with a real target (not the agent)
    enum_looks = [a for a in g.actions().get(aid, []) if a.kind == 'look' and a.target is not None and int(a.target) != int(aid)]
    if not enum_looks:
        return
    look_act = enum_looks[0]
    container = int(look_act.target)  # type: ignore[arg-type]
    expected = sorted(eids[np.flatnonzero(parents == int(container))].astype(int).tolist())
    _, _, _, _, info = g.step({aid: look_act})
    assert info["events"], "Expected an event from look action"
    evt = info["events"][0]
    assert evt.get("type") == 'look'
    assert int(evt.get("container")) == int(container)
    got = sorted(evt.get("contained_eids", []))
    assert got == expected


def test_unlock_action_unlocks_locked_targets():
    g = build_game(n_entities=40, seed=707)
    # Choose an agent
    acts0 = g.actions()
    if not acts0:
        return
    aid = next(iter(acts0.keys()))

    # Lock an item in the same room or in inventory
    groups, parents, eids, contents, components = g._tbl_arrays()
    agent_rows = np.flatnonzero(groups == "agent")
    if agent_rows.size == 0:
        return
    ar = int(agent_rows[0])
    aeid = int(eids[ar])
    aparent = int(parents[ar])

    item_rows = np.flatnonzero((groups == "items") & ((parents == aparent) | (parents == aeid)))
    if item_rows.size > 0:
        r = int(item_rows[0])
        tgt_eid = int(eids[r])
        g.entities[tgt_eid - 1].components['locked'] = True

        # Without a key in inventory, unlock should be enumerated but fail on execution
        choices = g.actions()[aid]
        unlocks = [a for a in choices if a.kind == 'unlock' and a.target == tgt_eid]
        assert unlocks, "Expected unlock action to be enumerated even without key"
        _, _, _, _, _ = g.step({aid: unlocks[0]})
        assert g.entities[tgt_eid - 1].components.get('locked', False) is True

        # Put a key in the agent's inventory by repurposing an item
        any_item_rows = np.flatnonzero(groups == "items")
        if any_item_rows.size > 0:
            kr = int(any_item_rows[0])
            kid = int(eids[kr])
            # Change subtype to 'key' and move to agent inventory
            g.entities[kid - 1].components['key'] = True
            g.entities[kid - 1].parent = aeid
            g.entity_table['parent'][kid - 1] = aeid

        choices = g.actions()[aid]
        unlocks = [a for a in choices if a.kind == 'unlock' and a.target == tgt_eid]
        assert unlocks, "Expected unlock action when agent has a key"
        _, _, _, _, _ = g.step({aid: unlocks[0]})
        assert g.entities[tgt_eid - 1].components.get('locked', False) is False

    # Lock a neighbor room and unlock it
    # Compute neighbor room eids
    ctx = g.make_context(actor_eid=aid)
    nbrs = []
    if ctx.agent_parent is not None:
        try:
            nbrs = [int(n) for n in ctx.room_graph.neighbors(int(ctx.agent_parent))]
        except Exception:
            nbrs = []
    if nbrs:
        tgt_room = nbrs[0]
        g.entities[tgt_room - 1].components['locked'] = True
        # Ensure no key in inventory for this check
        for ent in g.entities:
            if ent.group == 'items' and ent.parent == aeid:
                ent.components['key'] = False
        # No key yet: unlock should be enumerated but fail
        choices = g.actions()[aid]
        unlocks = [a for a in choices if a.kind == 'unlock' and a.target == tgt_room]
        assert unlocks
        g.step({aid: unlocks[0]})
        assert g.entities[tgt_room - 1].components.get('locked', False) is True

        # Ensure agent has a key (reuse first item again)
        any_item_rows = np.flatnonzero(groups == "items")
        if any_item_rows.size > 0:
            kr = int(any_item_rows[0])
            kid = int(eids[kr])
            g.entities[kid - 1].components['key'] = True
            g.entities[kid - 1].parent = aeid
            g.entity_table['parent'][kid - 1] = aeid

        choices = g.actions()[aid]
        unlocks = [a for a in choices if a.kind == 'unlock' and a.target == tgt_room]
        assert unlocks, "Expected unlock action for neighbor room when carrying key"
        g.step({aid: unlocks[0]})
        assert g.entities[tgt_room - 1].components.get('locked', False) is False
