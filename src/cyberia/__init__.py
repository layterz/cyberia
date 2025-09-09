import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from .gen import Spawner


# ---------------- Core entities ----------------

class Entity:
    __slots__ = ("eid", "group", "parent", "components", "content")

    def __init__(self, eid: int, group: str, parent: int, components: Optional[Dict[str, Any]] = None):
        self.eid = eid
        self.group = group
        self.parent = parent
        self.components = dict(components or {})
        self.content = ''

    def __repr__(self):
        return f"{self.eid}: {self.group}"


@dataclass
class StateDelta:
    groups: Optional[np.ndarray] = None
    parents: Optional[np.ndarray] = None
    eids: Optional[np.ndarray] = None
    nodes: Optional[np.ndarray] = None
    contents: Optional[np.ndarray] = None
    components: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Context:
    eids: np.ndarray
    groups: np.ndarray
    parents: np.ndarray
    components_by_eid: Dict[int, Dict[str, Any]]
    agent_row: Optional[int]
    agent_eid: Optional[int]
    agent_parent: Optional[int]
    room_graph: Any
    rng: np.random.Generator

# ---------------- World ----------------

class World:
    WORLD_ID = 0

    def __init__(self, types: dict, actions: Optional[List[Any]] = None, description: str = None):
        self.types = types
        self.actions = actions or []
        self.description: Optional[str] = description
        
    def _systems(self) -> Dict[str, 'System']:
        return {sys.name: sys for sys in (self.actions or [])}

    def masks(self, ctx: Context) -> Dict[str, np.ndarray]:
        defs = self._systems()
        return {name: np.asarray(defn.filter(ctx), dtype=bool).reshape(-1) for name, defn in defs.items()}

    def enumerate(self, ctx: Context) -> List['Action']:
        out: List[Action] = []
        defs = self._systems()
        masks = self.masks(ctx)
        eids = ctx.eids
        for name, defn in defs.items():
            m = masks[name]
            if defn.requires_target:
                out += [Action(kind=name, target=int(e), actor=(int(ctx.agent_eid) if ctx.agent_eid is not None else None)) for e in eids[m]]
            else:
                if m.any():
                    out.append(Action(kind=name, target=None, actor=(int(ctx.agent_eid) if ctx.agent_eid is not None else None)))
        return out

    def validate(self, ctx: Context, action: 'Action') -> bool:
        defs = self._systems()
        defn = defs.get(action.kind)
        if defn is None:
            return False
        m = defn.filter(ctx).astype(bool).reshape(-1)
        if not defn.requires_target:
            return m.any()
        if action.target is None:
            return False
        return action.target in set(ctx.eids[m].tolist())

    def execute(self, ctx: Context, action: 'Action') -> 'ActionResult':
        defs = self._systems()
        defn = defs.get(action.kind)
        if defn is None:
            return ActionResult(ok=False, event={"type": action.kind, "reason": "unknown_action"})
        if not self.validate(ctx, action):
            return ActionResult(ok=False, event={"type": action.kind, "reason": "illegal_action", "target": action.target})
        return defn.exec(ctx, action)

# ---------------- Action system ----------------

@dataclass(frozen=True)
class Action:
    kind: str
    target: Optional[int] = None
    params: Optional[Dict[str, Any]] = None
    actor: Optional[int] = None


@dataclass
class ActionResult:
    ok: bool
    event: Dict[str, Any]
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    delta: Optional[StateDelta] = None


@dataclass(frozen=True)
class System:
    name: str
    requires_target: bool = True

    def filter(self, ctx: Context) -> np.ndarray:
        raise NotImplementedError

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        raise NotImplementedError
 

# ---------------- Goals ----------------

@dataclass
class Goal:
    name: str
    event_type: Optional[str] = None  # e.g., "take" or "move"; None = any
    event_match: Optional[Dict[str, Any]] = None  # exact-key matches on event dict
    reward: float = 0.0
    terminal: bool = False
    description: Optional[str] = None

    def matches(self, event: Dict[str, Any]) -> bool:
        if self.event_type is not None and event.get("type") != self.event_type:
            return False
        if self.event_match:
            for k, v in self.event_match.items():
                if event.get(k) != v:
                    return False
        return True

# ---------------- Game ----------------

class Game:
    def __init__(
        self,
        world: World,
        n_entities: int,
        seed: int = 42,
        h: Optional[int] = None,
        w: Optional[int] = None,
        density: float = 0.3,
        loop_frac: float = 0.2,
        goals: Optional[List[Goal]] = None,
    ):
        self.timestep = 0
        self.world = world
        self.entities: List[Entity] = []
        self.entity_table: Dict[str, Any] = {}
        self.map: Any = nx.Graph()
        self.eid_to_node: Dict[int, Tuple[int, int]] = {}
        self.seed: int = seed if seed is not None else random.randint(0, 2**8)
        self._rng_root = np.random.default_rng(seed)
        self.events: List[Tuple[Action, ActionResult]] = []
        self.goals: List[Goal] = list(goals) if goals is not None else []

        spawner = Spawner(world)
        spawner(self, n_entities=n_entities, seed=seed, h=h, w=w, density=density, loop_frac=loop_frac)

    def _tbl_arrays(self):
        tbl = self.entity_table
        groups = np.asarray(tbl["group"])
        parents = np.asarray(tbl["parent"])
        eids = np.asarray(tbl["eid"])
        contents = np.asarray(tbl.get("content", [getattr(e, "content", None) for e in self.entities]), dtype=object)
        components = np.asarray(tbl.get("components", [dict(getattr(e, "components", {})) for e in self.entities]), dtype=object)
        return groups, parents, eids, contents, components

    def _agent_ctx_raw(self) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        groups, parents, eids, _, _ = self._tbl_arrays()
        agent_rows = np.flatnonzero(groups == "agent")
        if len(agent_rows) == 0:
            return None, None, None
        r = int(agent_rows[0])
        return r, int(eids[r]), int(parents[r])

    def _all_agents(self) -> Tuple[np.ndarray, np.ndarray]:
        groups, parents, eids, _, _ = self._tbl_arrays()
        agent_rows = np.flatnonzero(groups == "agent")
        return eids[agent_rows], parents[agent_rows]

    def make_context(self, actor_eid: Optional[int] = None) -> Context:
        groups, parents, eids, _, _ = self._tbl_arrays()
        if actor_eid is None:
            ar, aeid, aparent = self._agent_ctx_raw()
        else:
            rows = np.flatnonzero(eids == int(actor_eid))
            if len(rows) == 0:
                ar, aeid, aparent = None, None, None
            else:
                r = int(rows[0])
                ar, aeid, aparent = r, int(eids[r]), int(parents[r])
        step_seed = self._rng_root.bit_generator.random_raw() ^ np.uint64(self.timestep)
        step_rng = np.random.default_rng(int(step_seed & 0xFFFFFFFF))
        components_by_eid = {int(e.eid): dict(e.components) for e in self.entities}
        return Context(
            eids=eids,
            groups=groups,
            parents=parents,
            components_by_eid=components_by_eid,
            agent_row=ar,
            agent_eid=aeid,
            agent_parent=aparent,
            room_graph=self.map,
            rng=step_rng,
        )

    def apply_delta(self, delta: Optional[StateDelta]):
        if not delta:
            return
        ents = self.entities
        tbl = self.entity_table
        n = len(ents)
        def each_idx(arr):
            for i in range(n):
                yield i, (None if arr is None else arr[i])

        # groups
        if delta.groups is not None:
            for i, val in each_idx(delta.groups):
                if val is not None:
                    ents[i].group = str(val)
                    tbl["group"][i] = str(val)
        # parents
        if delta.parents is not None:
            for i, val in each_idx(delta.parents):
                if val is not None:
                    ents[i].parent = int(val)
                    tbl["parent"][i] = int(val)
        # eids (rarely changes)
        if delta.eids is not None:
            for i, val in each_idx(delta.eids):
                if val is not None:
                    ents[i].eid = int(val)
                    tbl["eid"][i] = int(val)
        # no explicit node field; positions live in room_graph
        # contents
        if delta.contents is not None:
            for i, val in each_idx(delta.contents):
                if val is not None:
                    ents[i].content = val
                    if "content" in tbl:
                        tbl["content"][i] = val
        # components (replace with provided dict)
        if delta.components is not None:
            for i, val in each_idx(delta.components):
                if val is not None:
                    ents[i].components = dict(val)
                    if "components" in tbl:
                        tbl["components"][i] = dict(val)

    def actions(self) -> Dict[int, List[Action]]:
        eids, _ = self._all_agents()
        out: Dict[int, List[Action]] = {}
        for aid in eids.tolist():
            ctx = self.make_context(actor_eid=int(aid))
            out[int(aid)] = self.world.enumerate(ctx)
        return out

    def observe(self) -> Dict[int, Tuple[Optional[Entity], np.ndarray, np.ndarray]]:
        groups, parents, eids, _, _ = self._tbl_arrays()
        agent_eids, agent_parents = self._all_agents()
        obs: Dict[int, Tuple[Optional[Entity], np.ndarray, np.ndarray]] = {}
        for aeid, aparent in zip(agent_eids.tolist(), agent_parents.tolist()):
            rows = np.flatnonzero((parents == int(aparent)) & (eids != int(aeid)))
            inventory_rows = np.flatnonzero(parents == int(aeid))
            loc_ent = self.entities[int(aparent) - 1] if isinstance(aparent, (int, np.integer)) and int(aparent) > 0 else None
            room_obs = np.take(self.entities, eids[rows] - 1) if rows.size > 0 else np.array([], dtype=object)
            inv_obs = np.take(self.entities, eids[inventory_rows] - 1) if inventory_rows.size > 0 else np.array([], dtype=object)
            obs[int(aeid)] = (loc_ent, room_obs, inv_obs)
        return obs

    def step(self, actions: Dict[int, Action]):
        pairs: List[Tuple[int, Action]] = []
        # Accept only a mapping of agent id -> Action. Do not coerce other shapes.
        for aid, act in actions.items():
            if act.actor is None:
                act = Action(kind=act.kind, target=act.target, params=act.params, actor=int(aid))
            pairs.append((int(aid), act))

        rewards: Dict[int, float] = {}
        events: List[Dict[str, Any]] = []
        terminated = False
        truncated = False

        for aid, act in pairs:
            ctx = self.make_context(actor_eid=aid)
            result = self.world.execute(ctx, act)
            self.apply_delta(result.delta)
            rewards[aid] = rewards.get(aid, 0.0) + float(result.reward)
            evt = {"actor": aid, "type": act.kind, **result.event}
            events.append(evt)
            terminated = terminated or bool(result.terminated)
            truncated = truncated or bool(result.truncated)
            self.events.append((act, result))

            for g in self.goals:
                if g.matches(evt):
                    rewards[aid] = rewards.get(aid, 0.0) + float(g.reward)
                    if g.terminal:
                        terminated = True
            if terminated:
                break

        obs = self.observe()
        info = {"timestep": self.timestep, "events": events}
        self.timestep += 1
        return obs, rewards, terminated, truncated, info

    def __call__(self, action: Any):
        return self.step(action)


__all__ = [
    "Entity",
    "World",
    "Action",
    "StateDelta",
    "ActionResult",
    "Goal",
    "Context",
    "System",
    "Game",
]
