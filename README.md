[wip] cyberia
---

A framework for building complex narrarive environments with verifiable rewards.

This is most similar to TextWorld, but differs in a few important ways:
- Multi-agent by default
- Uses LLMs to generate rich narrative content
- Support open-endedness by allowing worlds to be regenerated mid-flight
- World dynamics to evolve the environment indepentently from agent actions

Note: this is very much a work in progress. The current state is a rough proof of concept that points in the direction, but many things are poorly implemented or haven't been built yet.

Usage
---

Run a programatic example with main.py

```bash
uv run main.py --steps 1 --n-entities 16 --world-description "..."
```

Or use the interactive cli

```bash
uv run cyberia --n-entities 16 --debug --world-description "..."
```