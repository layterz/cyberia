from typing import List

import numpy as np

from . import Action, Context, System, ActionResult, StateDelta


class MoveAction(System):
    def __init__(self):
        super().__init__(name="move", requires_target=True)

    def _neighbor_room_eids(self, ctx: Context) -> List[int]:
        if ctx.agent_eid is None or ctx.agent_parent is None:
            return []
        if ctx.room_graph is None:
            return []
        try:
            return [int(n) for n in ctx.room_graph.neighbors(int(ctx.agent_parent))]
        except Exception:
            return []

    def filter(self, ctx: Context) -> np.ndarray:
        N = ctx.eids.shape[0]
        if ctx.agent_eid is None:
            return np.zeros(N, dtype=bool)
        nbrs = self._neighbor_room_eids(ctx)
        if not nbrs:
            return np.zeros(N, dtype=bool)
        is_location = ctx.groups == "location"
        is_neighbor = np.isin(ctx.eids, np.asarray(nbrs, dtype=ctx.eids.dtype))
        locked_arr = np.asarray([bool(ctx.components_by_eid.get(int(e), {}).get('locked', False)) for e in ctx.eids])
        not_locked = ~locked_arr
        return is_location & is_neighbor & not_locked

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        if action.target is None:
            return ActionResult(ok=False, event={"reason": "missing_target"})
        legal = set(ctx.eids[self.filter(ctx)].tolist())
        tgt = int(action.target)
        if tgt not in legal:
            return ActionResult(ok=False, event={"reason": "illegal_target", "target": tgt})
        # capture target components for goal matching
        components = ctx.components_by_eid.get(tgt, {})
        # Build a parents delta array updating the agent's parent to tgt
        N = ctx.eids.shape[0]
        parents = np.array([None] * N, dtype=object)
        if ctx.agent_row is not None:
            parents[int(ctx.agent_row)] = int(tgt)
        delta = StateDelta(parents=parents)
        evt = {"from": int(ctx.agent_parent), "to": tgt, "to_components": components}
        for k, v in components.items():
            evt[f"to_{k}"] = v
        return ActionResult(ok=True, event=evt, delta=delta)


class TakeAction(System):
    def __init__(self):
        super().__init__(name="take", requires_target=True)

    def filter(self, ctx: Context) -> np.ndarray:
        N = ctx.eids.shape[0]
        if ctx.agent_eid is None or ctx.agent_parent is None:
            return np.zeros(N, dtype=bool)
        is_item = ctx.groups == "items"
        same_room = ctx.parents == int(ctx.agent_parent)
        not_carried = ctx.parents != int(ctx.agent_eid)
        locked_arr = np.asarray([bool(ctx.components_by_eid.get(int(e), {}).get('locked', False)) for e in ctx.eids])
        not_locked = ~locked_arr
        return is_item & same_room & not_carried & not_locked

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        if action.target is None:
            return ActionResult(ok=False, event={"reason": "missing_target"})
        legal_targets = set(ctx.eids[self.filter(ctx)].tolist())
        tgt = int(action.target)
        if tgt not in legal_targets:
            return ActionResult(ok=False, event={"reason": "illegal_target", "target": tgt})
        row = int(np.flatnonzero(ctx.eids == tgt)[0])
        old_parent = int(ctx.parents[row])
        N = ctx.eids.shape[0]
        parents = np.array([None] * N, dtype=object)
        parents[row] = int(ctx.agent_eid)
        delta = StateDelta(parents=parents)
        components = ctx.components_by_eid.get(tgt, {})
        evt = {"item": tgt, "from": old_parent, "to": int(ctx.agent_eid), "item_components": components}
        for k, v in components.items():
            evt[f"item_{k}"] = v
        # Derive common semantics without special-casing trait keys:
        # mark consumable when any trait value denotes a food-like item.
        if not bool(components.get("consumable", False)):
            if any((isinstance(v, str) and v.lower() == "food") for v in components.values()):
                evt["item_consumable"] = True
        return ActionResult(ok=True, event=evt, delta=delta)


class LookAction(System):
    def __init__(self):
        # Enumerates targetable looks and a special no-target encoded as target=agent_eid
        super().__init__(name="look", requires_target=True)

    def filter(self, ctx: Context) -> np.ndarray:
        N = ctx.eids.shape[0]
        if ctx.agent_eid is None:
            return np.zeros(N, dtype=bool)
        # Legal targets:
        # - the agent themself (represents no-target generic look)
        # - any entity in the same room as the agent
        # - any entity carried by the agent
        same_room = (ctx.parents == int(ctx.agent_parent)) if ctx.agent_parent is not None else np.zeros(N, dtype=bool)
        carried = ctx.parents == int(ctx.agent_eid)
        self_row = (ctx.eids == int(ctx.agent_eid))
        legal = same_room | carried | self_row
        return legal

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        # Construct a lightweight observation view by EIDs
        if ctx.agent_eid is None:
            return ActionResult(ok=False, event={"reason": "no_agent"})
        # Targeted look: if target equals the agent's eid, treat as generic; else return contents of target
        if action.target is not None:
            tgt = int(action.target)
            if ctx.agent_eid is not None and tgt == int(ctx.agent_eid):
                # fall through to generic look below
                pass
            else:
                contained_rows = np.flatnonzero(ctx.parents == tgt)
                contained_eids = ctx.eids[contained_rows].astype(int).tolist() if contained_rows.size > 0 else []
                return ActionResult(ok=True, event={"container": tgt, "contained_eids": contained_eids}, delta=None)

        # Generic look: current location and inventory
        room_rows = np.flatnonzero((ctx.parents == int(ctx.agent_parent)) & (ctx.eids != int(ctx.agent_eid))) if ctx.agent_parent is not None else []
        inv_rows = np.flatnonzero(ctx.parents == int(ctx.agent_eid))
        location_eid = int(ctx.agent_parent) if ctx.agent_parent is not None else None
        room_eids = ctx.eids[room_rows].astype(int).tolist() if len(room_rows) > 0 else []
        inventory_eids = ctx.eids[inv_rows].astype(int).tolist() if len(inv_rows) > 0 else []
        evt = {"location": location_eid, "room_eids": room_eids, "inventory_eids": inventory_eids}
        return ActionResult(ok=True, event=evt, delta=None)


class UnlockAction(System):
    def __init__(self):
        super().__init__(name="unlock", requires_target=True)

    def _neighbor_room_eids(self, ctx: Context) -> List[int]:
        if ctx.agent_parent is None:
            return []
        if ctx.room_graph is None:
            return []
        try:
            return [int(n) for n in ctx.room_graph.neighbors(int(ctx.agent_parent))]
        except Exception:
            return []

    def filter(self, ctx: Context) -> np.ndarray:
        N = ctx.eids.shape[0]
        if ctx.agent_eid is None:
            return np.zeros(N, dtype=bool)
        is_locked = np.asarray([bool(ctx.components_by_eid.get(int(e), {}).get('locked', False)) for e in ctx.eids])
        # items: in same room or carried
        is_item = ctx.groups == "items"
        same_room = ctx.parents == int(ctx.agent_parent) if ctx.agent_parent is not None else False
        carried = ctx.parents == int(ctx.agent_eid)

        # locations: neighbor rooms
        neighbor_eids = self._neighbor_room_eids(ctx)
        is_location = ctx.groups == "location"
        is_neighbor = np.isin(ctx.eids, np.asarray(neighbor_eids, dtype=ctx.eids.dtype)) if neighbor_eids else np.zeros(N, dtype=bool)

        item_ok = is_item & (same_room | carried)
        loc_ok = is_location & is_neighbor
        # Enumerate potential targets even if prerequisites (key) are not met
        return is_locked & (item_ok | loc_ok)

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        if action.target is None:
            return ActionResult(ok=False, event={"reason": "missing_target"})
        legal = set(ctx.eids[self.filter(ctx)].tolist())
        tgt = int(action.target)
        if tgt not in legal:
            return ActionResult(ok=False, event={"reason": "illegal_target", "target": tgt})
        # Check prerequisite: agent must possess a key
        has_key = False
        if ctx.agent_eid is not None:
            inv_rows = np.flatnonzero(ctx.parents == int(ctx.agent_eid))
            if inv_rows.size > 0:
                inv_eids = set(int(e) for e in ctx.eids[inv_rows].tolist())
                for ie in inv_eids:
                    tr = ctx.components_by_eid.get(int(ie), {})
                    if tr.get("key") is True:
                        has_key = True
                        break
        if not has_key:
            return ActionResult(ok=False, event={"reason": "requires_key", "target": tgt})
        # Build components delta: clone target components and set locked=False
        N = ctx.eids.shape[0]
        components_arr = np.array([None] * N, dtype=object)
        tgt_row = int(np.flatnonzero(ctx.eids == tgt)[0])
        new_components = dict(ctx.components_by_eid.get(tgt, {}))
        new_components['locked'] = False
        components_arr[tgt_row] = new_components
        delta = StateDelta(components=components_arr)
        return ActionResult(ok=True, event={"target": tgt, "unlocked": True}, delta=delta)


__all__ = [
    "MoveAction", 
    "TakeAction",
    "LookAction",
    "UnlockAction",
]
