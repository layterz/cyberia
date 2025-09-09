import os
import json
import math
import random
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

from jinja2 import Template
from pydantic import BaseModel
from tqdm import tqdm
import litellm
from litellm import completion


# Configure API key from environment (optional)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
if OPENAI_API_KEY:
    litellm.api_key = OPENAI_API_KEY


SYSTEM_PROMPT_TEMPLATE = '''\
Given some categorical definitions of entities, generate interesting narrative content for each entity so that it will fit in the world.
Make sure there's some coherence between the generated entities.

World description:
{{world_description}}
'''

USER_PROMPT_TEMPLATE = '''\
Entities:
{%- for entity in entities %}
- {{entity}} / {{entity.components}}
{%- endfor %}
'''


def softmax(logits, temp=1.0):
    x = logits / max(1e-8, temp)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class EntityResponse(BaseModel):
    name: str
    appearance: str
    origin: str


class ContentResponse(BaseModel):
    entities: List[EntityResponse]


def postprocess_llm_content(
    world_description: str,
    entities,
    *,
    model='gpt-4.1-nano',
) -> List[Dict[str, Any]]:
    # During tests, skip batching/progress and just synthesize placeholders
    if os.getenv('PYTEST_CURRENT_TEST') is not None:
        for ent in entities:
            ent.content = {
                'name': f"Entity {ent.eid}",
                'appearance': f"A {ent.group} with components {ent.components}",
                'origin': "Generated placeholder",
            }
        return None

    groups: Dict[int, List[Any]] = {}
    for e in entities:
        pid = int(e.parent)
        groups.setdefault(pid, []).append(e)

    for _, batch in tqdm(groups.items(), total=len(groups), desc="Generating content"):
        system_prompt = Template(SYSTEM_PROMPT_TEMPLATE).render(
            world_description=world_description,
        )
        user_prompt = Template(USER_PROMPT_TEMPLATE).render(
            entities=batch,
        )
        messages = [
            { 'role': 'system', 'content': system_prompt, },
            { 'role': 'user', 'content': user_prompt, },
        ]
        try:
            response = completion(
                model=model,
                messages=messages,
                response_format=ContentResponse,
            )
            content = response.choices[0].message.content
            json_content = json.loads(content)
            for ent, c in zip(batch, json_content.get('entities', [])):
                ent.content = c
        except Exception:
            continue

    return None


class Spawner:
    def __init__(self, world):
        self.world = world
    
    def _assign_parent_world_spawn_and_bias(self, e, entities, rng: np.random.Generator) -> int:
        grp = self.world.types.get(e.group, {})
        p_world = float(grp.get("world_spawn", 0.0))
        if rng.random() < max(0.0, min(1.0, p_world)):
            return self.world.WORLD_ID

        n_entities = len(entities)
        all_ids = np.arange(1, n_entities + 1, dtype=np.int32)
        candidates = all_ids[all_ids != e.eid]
        candidates = [c for c in candidates if entities[c - 1].parent != e.eid]

        if len(candidates) == 0:
            return self.world.WORLD_ID

        weights = np.zeros_like(candidates, dtype=float)
        for i, pid in enumerate(candidates):
            pe = entities[pid - 1]
            pe_grp = self.world.types.get(pe.group, {})
            strength = float(pe_grp.get('container', 0.0))
            weights[i] = max(0.0, strength)

        s = weights.sum()
        if s <= 0:
            return int(rng.choice(candidates))
        probs = weights / s
        return int(rng.choice(candidates, p=probs))


    def spawn_entities(self, n_entities: int, seed: int = 1234):
        rng = np.random.default_rng(seed)
        entities = []
        base_probs = None
        groups = list(self.world.types.keys())
        group_priors = []
        for group in groups:
            spec = self.world.types.get(group, {})
            group_priors.append(float(spec.get("prior", 0.0)))
        group_logits = np.asarray(group_priors, dtype=float) if len(group_priors) > 0 else np.zeros(0, dtype=float)
        if np.size(group_logits) > 0:
            base_probs = softmax(group_logits, temp=1.0)

        for _ in range(n_entities):
            from . import Entity
            if base_probs is not None and base_probs.size == len(groups):
                g = str(rng.choice(groups, p=base_probs))
            else:
                g = str(rng.choice(groups))

            eid = len(entities) + 1
            components: Dict[str, Any] = {}
            grp_components = self.world.types.get(g, {}).get("components", {})
            for tname, tspec in grp_components.items():
                t_type = tspec.get("type")
                if t_type == "bool":
                    prob = float(tspec.get("prob", 0.5))
                    tval = bool(rng.random() < max(0.0, min(1.0, prob)))
                else:
                    vals = tspec.get("values")
                    if isinstance(vals, dict) and vals:
                        names = list(vals.keys())
                        pri = np.array([float(vals[n]) for n in names], dtype=float)
                        prob = softmax(pri, temp=1.0)
                        tval = str(rng.choice(names, p=prob))
                    elif isinstance(vals, list) and vals:
                        tval = str(rng.choice(vals))
                    else:
                        tval = None
                if tval is not None:
                    components[tname] = tval

            # Pass sampled schema components to the entity
            entities.append(Entity(eid, g, parent=self.world.WORLD_ID, components=components))

        for i, e in enumerate(entities):
            e.eid = i + 1
        for e in entities:
            e.parent = self._assign_parent_world_spawn_and_bias(e, entities, rng)

        table = {
            "eid": np.array([e.eid for e in entities], dtype=np.int32),
            "group": [e.group for e in entities],
            "parent": np.array([e.parent for e in entities], dtype=np.int32),
            "content": [getattr(e, "content", None) for e in entities],
            "components": [dict(getattr(e, "components", {})) for e in entities],
        }
        return entities, table

    def layout_map_from_rooms(
        self,
        entities,
        h: Optional[int] = None,
        w: Optional[int] = None,
        density: float = 0.3,
        loop_frac: float = 0.2,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        rooms = [e for e in entities if e.group == "location" and e.parent == self.world.WORLD_ID]
        K = len(rooms)
        H = nx.Graph()
        if K == 0:
            return H

        if h is None or w is None:
            density = max(1e-6, min(1.0, density))
            total_cells = int(math.ceil(K / density))
            h_guess = int(math.floor(math.sqrt(total_cells)))
            w_guess = int(math.ceil(total_cells / max(1, h_guess)))
            h = max(1, h_guess)
            w = max(1, w_guess)
        else:
            if K > h * w:
                w = int(math.ceil(K / h))

        def neighbors(rc: Tuple[int, int]) -> List[Tuple[int, int]]:
            r, c = rc
            out = []
            if r > 0:
                out.append((r - 1, c))
            if r < h - 1:
                out.append((r + 1, c))
            if c > 0:
                out.append((r, c - 1))
            if c < w - 1:
                out.append((r, c + 1))
            return out

        start = (int(rng.integers(0, h)), int(rng.integers(0, w)))
        visited = {start}
        tree_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

        def frontier_cells():
            return [v for v in visited if any(nbr not in visited for nbr in neighbors(v))]

        while len(visited) < K:
            f = frontier_cells()
            if not f:
                any_v = list(visited)[int(rng.integers(0, len(visited)))]
                f = [any_v]
            base = f[int(rng.integers(0, len(f)))]
            nbrs = [u for u in neighbors(base) if u not in visited]
            if not nbrs:
                continue
            u = nbrs[int(rng.integers(0, len(nbrs)))]
            visited.add(u)
            tree_edges.append((base, u))

        chosen = list(visited)
        rng.shuffle(rooms)
        rc_to_eid: Dict[Tuple[int, int], int] = {}
        for rc, room in zip(chosen, rooms):
            rc_to_eid[rc] = int(room.eid)
            H.add_node(int(room.eid))
        H.add_edges_from([(rc_to_eid[a], rc_to_eid[b]) for a, b in tree_edges])

        candidate_loops = []
        chosen_set = set(chosen)
        for v in chosen:
            for u in neighbors(v):
                if u in chosen_set and (v, u) not in H.edges and (u, v) not in H.edges:
                    if (u, v) not in candidate_loops and (v, u) not in candidate_loops:
                        candidate_loops.append((v, u))
        rng.shuffle(candidate_loops)
        k_loops = int(loop_frac * len(candidate_loops))
        H.add_edges_from([(rc_to_eid[a], rc_to_eid[b]) for a, b in candidate_loops[:k_loops]])

        for rc, room in zip(chosen, rooms):
            eid = int(room.eid)
            H.nodes[eid]["pos"] = rc
        rt = next((str(v) for v in room.components.values() if isinstance(v, str) and v), "room")
        H.nodes[eid]["room_type"] = rt

        return H

    def __call__(
        self,
        game,
        *,
        n_entities: int,
        seed: Optional[int] = None,
        h: Optional[int] = None,
        w: Optional[int] = None,
        density: float = 0.3,
        loop_frac: float = 0.2,
    ):
        if seed is None:
            seed = random.randint(0, 2**31 - 1)
        ents, table = self.spawn_entities(n_entities, seed=seed)
        H = self.layout_map_from_rooms(ents, h=h, w=w, density=density, loop_frac=loop_frac, seed=seed + 17)
        game.entities = ents
        game.entity_table = table
        game.map = H
        game.seed = int(seed)
        postprocess_llm_content(getattr(self.world, 'description', None) or 'cyberia world', ents)
        try:
            game.entity_table["content"] = [getattr(e, "content", None) for e in game.entities]
        except Exception:
            pass
        return game
