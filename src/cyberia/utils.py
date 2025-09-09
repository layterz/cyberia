from typing import Any, Dict, List

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx

from . import Entity, Game


def visualize_map(game: Game):
    """
    Draw the room map: nodes are placed rooms (locations with parent=WORLD),
    colored by room subtype. Empty grid cells are not drawn.
    """
    H: nx.Graph = game.map
    if H.number_of_nodes() == 0:
        print("No rooms parented to WORLD; map is empty.")
        return

    room_types = sorted({H.nodes[n].get('room_type', 'room') for n in H.nodes()})
    cmap = matplotlib.colormaps['tab10']
    rt2idx = {rt: i for i, rt in enumerate(room_types)}
    node_colors = [cmap(rt2idx[H.nodes[n].get('room_type', 'room')]) for n in H.nodes()]
    pos = {}
    for eid in H.nodes():
        rc = H.nodes[eid].get('pos')
        if isinstance(rc, tuple) and len(rc) == 2:
            pos[eid] = (rc[1], -rc[0])
        else:
            pos[eid] = (0.0, 0.0)

    plt.figure(figsize=(8, 6))
    # Determine locked status for room nodes (from components)
    ents: List[Entity] = game.entities
    locked_by_eid = {e.eid: bool(e.components.get('locked', False)) for e in ents}
    node_edgecolors = []
    node_linewidths = []
    for n in H.nodes():
        eid = int(n)
        is_locked = bool(locked_by_eid.get(eid, False))
        node_edgecolors.append((0.80, 0.15, 0.15, 0.95) if is_locked else (0, 0, 0, 0.6))
        node_linewidths.append(2.0 if is_locked else 0.8)

    # Draw edges and nodes with custom outlines for locked rooms
    nx.draw_networkx_edges(H, pos, width=1.0, edge_color=(0, 0, 0, 0.35))
    nx.draw_networkx_nodes(
        H,
        pos,
        node_size=260,
        node_color=node_colors,
        linewidths=node_linewidths,
        edgecolors=node_edgecolors,
    )
    for n in H.nodes():
        lbl = H.nodes[n].get('room_type', '')
        plt.text(pos[n][0], pos[n][1], lbl[:6], fontsize=8, ha='center', va='center', color='white')
    plt.axis('off')
    plt.title("Room map from WORLD-parented locations")
    plt.show()


def visualize_containment(game: Game, max_nodes: int = 200):
    """
    Draw the containment graph (WORLD -> entities). If there are many nodes,
    only draw up to max_nodes to keep it legible.
    """
    ents: List[Entity] = game.entities
    n = len(ents)
    limit = min(n, max_nodes)

    G = nx.DiGraph()
    G.add_node(0, label="WORLD", color="#333333", shape="square")

    # Distinct fill colors per main group
    group_colors = {
        "agent": "#ff7f0e",    # orange
        "location": "#1f77b4", # blue
        "items": "#2ca02c",    # green
    }
    for e in ents[:limit]:
        display = next((str(v) for v in e.components.values() if isinstance(v, str) and v), 'entity')
        label = f"{e.eid}:{e.group}.{display}"
        fill = group_colors.get(e.group, "#7f7f7f")
        G.add_node(e.eid, label=label, color=fill)
        if e.parent == 0 or e.parent <= limit:
            G.add_edge(e.parent, e.eid)

    pos = nx.spring_layout(G, seed=0)
    node_colors = [G.nodes[n].get("color", "#7f7f7f") for n in G.nodes()]
    labels = {n: G.nodes[n].get("label", str(n)) for n in G.nodes()}

    plt.figure(figsize=(9, 7))
    # Outline locked entities
    ents_by_id = {e.eid: e for e in ents}
    edgecolors = []
    linewidths = []
    for n in G.nodes():
        if n == 0:
            edgecolors.append((0, 0, 0, 0.8))
            linewidths.append(0.6)
            continue
        e = ents_by_id.get(int(n))
        is_locked = bool(e.components.get('locked', False)) if e is not None else False
        edgecolors.append((0.80, 0.15, 0.15, 0.95) if is_locked else (0, 0, 0, 0.8))
        linewidths.append(2.0 if is_locked else 0.6)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=400, linewidths=linewidths, edgecolors=edgecolors)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>', width=0.8, alpha=0.6)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7)
    plt.axis('off')
    plt.title("Containment graph (entity-first spawn with world_spawn, container bias, and subtype caps)")
    plt.show()


__all__ = [
    "visualize_map",
    "visualize_containment",
]
