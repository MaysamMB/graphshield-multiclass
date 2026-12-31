"""Draw the training graph. Run from the repository root: python src/draw_graph.py

Colours use the true traffic types (device-status rule: at least 10 attack
connections that form at least 50% of the connections sent). No model is involved.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from graph import ROOT, build_graph, category_values, load_part

SUSPICIOUS, INTERNAL, EXTERNAL = "#d03b3b", "#2a78d6", "#a9a89f"
INK, MUTED = "#0b0b0b", "#52514e"


def suspicious_devices(data: pd.DataFrame) -> set[str]:
    sent = data.assign(attack=data["type"] != "normal").groupby("src_ip")["attack"]
    attacks, share = sent.sum(), sent.mean()
    return set(attacks[(attacks >= 10) & (share >= 0.5)].index)


def spread(place: dict, nodes: list[str], distance: float = 0.095) -> None:
    """Push the local devices apart until no two of them overlap."""
    for _ in range(300):
        moved = False
        for i, first in enumerate(nodes):
            for second in nodes[i + 1:]:
                gap = np.subtract(place[second], place[first])
                length = np.linalg.norm(gap)
                if length < distance:
                    step = gap / max(length, 1e-9) * (distance - length) / 2
                    place[first] = tuple(np.subtract(place[first], step))
                    place[second] = tuple(np.add(place[second], step))
                    moved = True
        if not moved:
            break


def positions(graph: nx.DiGraph) -> tuple[dict, list]:
    """Place the largest component on the left and the others in a column on the right."""
    parts = sorted(nx.weakly_connected_components(graph), key=len, reverse=True)
    place, centres = {}, []
    spots = [(0, 0, 1.0), (1.42, 0.42, 0.33), (1.42, -0.33, 0.13), (1.42, -0.75, 0.05)]
    for nodes, (x, y, radius) in zip(parts, spots, strict=True):
        undirected = nx.Graph(graph.subgraph(sorted(nodes)).to_undirected().edges())
        local = nx.kamada_kawai_layout(undirected) if len(nodes) > 2 else nx.circular_layout(undirected)
        points = np.array(list(local.values()))
        points -= (points.max(0) + points.min(0)) / 2
        points *= radius / np.linalg.norm(points, axis=1).max()
        place.update({node: (x + px, y + py) for node, (px, py) in zip(local, points)})
        centres.append((x, y + points[:, 1].min(), len(nodes)))
    return place, centres


def main() -> None:
    data = load_part("train")
    graph = build_graph(data, category_values(data))
    suspicious = suspicious_devices(data)
    place, centres = positions(graph)
    spread(place, [node for node in sorted(graph) if graph.nodes[node]["is_internal"]])
    figure, axes = plt.subplots(figsize=(10, 7.4), dpi=220)

    attack_pairs = set(data.loc[data["type"] != "normal", ["src_ip", "dst_ip"]]
                       .itertuples(index=False, name=None))
    normal = [edge for edge in graph.edges if edge not in attack_pairs]
    attack = [edge for edge in graph.edges if edge in attack_pairs]
    for edges, colour, alpha in ((normal, "#8f8e86", 0.35), (attack, SUSPICIOUS, 0.35)):
        nx.draw_networkx_edges(graph, place, edgelist=edges, edge_color=colour, alpha=alpha,
                               width=0.7, arrows=True, arrowsize=4, node_size=14, ax=axes)
    groups = [
        ([n for n, d in graph.nodes(data=True) if not d["is_internal"]], EXTERNAL, 13),
        ([n for n, d in graph.nodes(data=True) if d["is_internal"] and n not in suspicious], INTERNAL, 75),
        (sorted(suspicious), SUSPICIOUS, 130),
    ]
    for order, (nodes, colour, size) in enumerate(groups):
        drawn = nx.draw_networkx_nodes(graph, place, nodelist=nodes, node_color=colour, node_size=size,
                                       edgecolors="white", linewidths=0.4 if size < 20 else 1.1, ax=axes)
        drawn.set_zorder(3 + order)
    for ip in sorted(suspicious):
        name = "." + ip.split(".")[-1]
        # Two devices have a close neighbour on the right, so their labels move.
        offset, side = {".39": ((0, 8), "center"), ".193": ((-7, 3), "right")}.get(name, ((7, 4), "left"))
        label = axes.annotate(name, place[ip], xytext=offset, ha=side, textcoords="offset points",
                              fontsize=9.5, color=INK, weight="bold", zorder=9)
        label.set_path_effects([withStroke(linewidth=3, foreground="white")])
    for number, (x, y, size) in enumerate(centres, 1):
        family = "IPv4" if number == 1 else "IPv6"
        axes.text(x, y - 0.045, f"Component {number} ({family}): {size} nodes", ha="center", va="top",
                  fontsize=9.5, color=MUTED)
    counts = [len(nodes) for nodes, *_ in groups]
    marks = [("o", SUSPICIOUS, 10, f"Suspicious device, by the true labels ({counts[2]})"),
             ("o", INTERNAL, 8, f"Other local device ({counts[1]})"),
             ("o", EXTERNAL, 5, f"Address outside 192.168.1.0/24 ({counts[0]})")]
    handles = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor="white",
                      markersize=s, label=t) for m, c, s, t in marks]
    handles += [Line2D([], [], color=SUSPICIOUS, alpha=0.6, lw=1.6, label=f"Edge with attack connections ({len(attack)})"),
                Line2D([], [], color="#8f8e86", alpha=0.7, lw=1.6, label=f"Edge with normal connections only ({len(normal)})")]
    axes.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2,
                frameon=False, fontsize=9.5, labelcolor=INK)
    axes.set_aspect("equal")
    axes.axis("off")
    figure.savefig(ROOT / "reports/training_graph.png", bbox_inches="tight", facecolor="white", pad_inches=0.08)
    print({"suspicious": counts[2], "local": counts[1], "outside": counts[0],
           "attack_edges": len(attack), "normal_edges": len(normal)})


if __name__ == "__main__":
    main()
