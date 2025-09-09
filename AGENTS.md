# AGENTS.md

This document is a quick-start and set of working agreements for humans and AI agents contributing to this repository.

It explains what the project is, how to run and test it reliably, where things live, and how to extend it without breaking expectations.

## Project Overview

- Language: Python (>= 3.11)
- Package name: `cyberia`
- Layout: src-layout (`src/cyberia/`)
- Purpose: A small grid/graph-based “world” generator with a simple multi-agent action system and utilities for visualization.

### Key Modules

- `cyberia` (src/cyberia/__init__.py)
  - Core entities and APIs: `World`, `Game`, `Entity`
  - Systems framework: `Action` (event carrier), `System` (was `ActionDef`), `Context`, `ActionEngine`
  - Component-only model (no subtypes): Entities have top-level fields `eid`, `group`, `parent`, `content` and an open-ended `components` dict.
- `cyberia.actions` (src/cyberia/actions.py)
  - Built-ins: `MoveAction`, `TakeAction`
- `cyberia.gen` (src/cyberia/gen.py)
  - LLM content generation: prompt templates and `postprocess_llm_content`
- `cyberia.utils` (src/cyberia/utils.py)
  - Visualizations: `visualize_map`, `visualize_containment`
- Tests: `tests/test_game.py` (pytest)
- Demo: `main.py` (constructs a world, steps it, and shows visualizations)

## Tooling & Environment

- Dependency and runner: `uv` (uses `.venv` and `uv.lock` when present)
- Packaging: `setuptools` with src-layout
- Test framework: `pytest`

### Standard Commands

- Run tests (installs the project and dev deps into the run environment):
  - `uv run --all-packages -q pytest -q`

- Run the demo script:
  - `uv run --all-packages python main.py`

Notes:
- Prefer `--all-packages` so the local package is installed and imports work without path hacks.
- Python is auto-discovered from `.venv`/`pyproject.toml`. Ensure you’re on Python 3.11.

## Repository Structure

```
src/
  cyberia/
    __init__.py        # World, Game, Action system
    actions.py         # MoveAction, TakeAction
    utils.py           # Visualization helpers
tests/
  test_game.py         # Pytest-based smoke/behavior tests
main.py                # Demo / manual sanity
pyproject.toml         # Packaging + dependencies (setuptools + uv compatible)
uv.lock                # Resolved dependency lock
.vscode/settings.json  # Hide caches and vendor dirs in VS Code explorer
```

## Design Notes

- World generation:
  - Component-only model (no subtypes). Entities are sampled by `group`. Per-group `components` are sampled according to the `types` schema (boolean or categorical values).
  - Optional group-level priors: `types[group].prior` biases the count per group (uniform if omitted).
  - Optional group hints: `world_spawn`, `container` affect parent assignment/layout only.
  - Locations are laid out on a grid; additional edges create loops. The room graph uses room EIDs as node IDs and stores grid coordinates in `node['pos']`.
  - Content postprocessing: `cyberia.gen.postprocess_llm_content` generates per-entity `content`. During tests, it skips network and fills placeholders.
- Systems and actions:
  - `System.filter(ctx) -> np.ndarray[bool]` marks legal targets.
  - `System.exec(ctx, action) -> ActionResult` returns an event, reward, and optional `StateDelta` applied by `Game`.
  - `ActionEngine` enumerates, validates, and executes actions.
- Observations and stepping:
  - `Game.observe()` returns per-agent tuples of (location entity, room contents, inventory).
- `Game.step({...})` takes possibly multiple actions (by agent) and returns observations, rewards, flags, and event info.
  - Internal tables: `Game._tbl_arrays()` returns `(groups, parents, eids, contents, components)`.

### State Layout (no config dict)

- `World.gen(game, ...)` attaches generated state directly to the `Game` instance:
  - `game.entities: list[Entity]`
  - `game.entity_table: dict[str, array|list]` including `content` and `components`
  - `game.map: networkx.Graph` with room EIDs as nodes and optional `node['pos']=(r,c)`
  - `game.seed: int`
  The previous `game.config` dict is removed.

## Extension Guide

### Adding a New System (Action)

1. Create a subclass of `ActionDef` in `src/cyberia/actions.py`.
2. Implement `mask` and `exec`.
3. Register the new action by passing it to `World(types, actions=[...])` where used (e.g., in tests or `main.py`).
4. Add or update tests under `tests/` to cover legality, effects, and events.

StateDelta and example skeleton:

```python
class DropAction(System):
    def __init__(self):
        super().__init__(name="drop", requires_target=True)

    def filter(self, ctx: Context) -> np.ndarray:
        is_item = ctx.groups == "items"
        return is_item & (ctx.parents == int(ctx.agent_eid))

    def exec(self, ctx: Context, action: Action) -> ActionResult:
        tgt = int(action.target)
        # Build a parents delta array (None means no change)
        N = ctx.eids.shape[0]
        parents = np.array([None] * N, dtype=object)
        # Move target item to the agent's current room (parent of agent)
        if ctx.agent_parent is not None:
            row = int(np.flatnonzero(ctx.eids == tgt)[0])
            parents[row] = int(ctx.agent_parent)
        return ActionResult(
            ok=True,
            event={"item": tgt, "to": int(ctx.agent_parent) if ctx.agent_parent is not None else None},
            delta=StateDelta(parents=parents),
        )
```

### Adding New Entity Types

- The `types` schema (see `tests/test_game.py` or `main.py`) supports:
  - Group keys like `agent`, `location`, `items`.
  - Optional group-level fields: `prior` (sampling bias), `world_spawn` (float), `container` (float).
  - `components`: a mapping of component names to specs:
    - Boolean trait: `{ "type": "bool", "prob": 0.5 }`.
    - Categorical trait: `{ "values": {"name": prior, ...} }` or `{ "values": ["name", ...] }`.
- Subtypes are not supported; use components exclusively.
- Update your calling code’s `TYPES` dict; no changes to `cyberia` package are required unless new behavior is needed.

## Coding Conventions

- Type hints preferred; `dataclasses` are used for core structs.
- Keep changes minimal and focused; avoid breaking the public API without a version bump.
- Prefer deterministic RNG usage via `numpy.random.Generator` provided by `Game.make_context` and world generation.
- Packaging: do not use import path hacks; rely on proper src-layout and `uv run --all-packages`.
- Dependencies: add runtime deps under `[project.dependencies]` and test-only deps under `[dependency-groups.dev]` in `pyproject.toml`.

## Testing Strategy

- Use `pytest`; keep tests fast and deterministic.
- Start with targeted unit tests around any new action or world rule; then add light integration tests if needed.
- Run: `uv run --all-packages -q pytest -q`.

## VS Code

- Workspace settings hide caches like `__pycache__`, `.pytest_cache`, `*.egg-info`, `.venv`, `build`, `dist`.
- Adjust `.vscode/settings.json` if you want different visibility or search behavior.

## Decision Log (abridged)

- Adopted src-layout with installable package name `cyberia` (avoid `import src`).
- Configured packaging via `setuptools` and `pyproject.toml`.
- Standardized test invocation through `uv` with `--all-packages` to ensure the local project is installed for imports.
- Removed a manual test runner in favor of `pytest`.
- Removed legacy subtypes in favor of a trait-only model. No special-casing of `role`, `kind`, or `purpose` anywhere.
- `World.gen(game, ...)` now attaches state to `Game` fields (`entities`, `entity_table`, `map`, `eid_to_node`, `seed`) instead of returning a config dict.

## Common Pitfalls

- Import errors when running tools directly: ensure you use `uv run --all-packages ...` so `cyberia` is installed.
- Non-deterministic tests: use fixed seeds or the provided RNG.
- Tight coupling between actions and game: keep action logic in `cyberia.actions` and register via `World(..., actions=[...])`.
- Expect `locked` to be a component (e.g., `components['locked']`), not a top-level field or table column.

## Ask for Help

If an agent is uncertain about intent, data shapes, or extension points, prefer opening a short issue or adding a TODO in a PR for human review, rather than guessing. Keep diffs small and reversible.
