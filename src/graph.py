"""Build the communication graph of each data part with NetworkX.

Run from the repository root:
    python src/graph.py

Node: one IP address. Edge: all connections sent from one address to another.
Each part (train, val, test) gets its own graph, built from its own connections only,
so nothing from the validation or test part reaches training.

The traffic type is a label. It is never written to the node or edge files.
Values are raw: scaling belongs to the training step and is fitted on train only.
"""
import json
from ipaddress import ip_address, ip_network
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARTS = ["train", "val", "test"]
LOCAL_NETWORK = ip_network("192.168.1.0/24")
NODE_FEATURES = ["in_degree", "out_degree", "unique_peers", "flow_count", "src_bytes_total",
                 "dst_bytes_total", "src_pkts_total", "dst_pkts_total", "mean_duration",
                 "is_internal"]
VOLUMES = ["src_bytes", "dst_bytes", "src_pkts", "dst_pkts"]
CATEGORIES = ["proto", "conn_state", "service"]


def load_part(part: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / f"data/splits/{part}.csv", low_memory=False)


def is_internal(address: str) -> int:
    parsed = ip_address(address)
    return int(parsed.version == 4 and parsed in LOCAL_NETWORK)


def category_values(train: pd.DataFrame) -> dict[str, list[str]]:
    """List the categories seen in training. Any other value is counted as "other"."""
    return {column: sorted(train[column].unique()) for column in CATEGORIES}


def edge_table(data: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Aggregate the connections into one row per (source, destination) pair."""
    pairs = data.groupby(["src_ip", "dst_ip"])
    edges = pairs.size().to_frame("connections")
    for column in VOLUMES:
        edges[f"{column}_sum"] = pairs[column].sum()
        edges[f"{column}_mean"] = pairs[column].mean()
    edges["missed_bytes_sum"] = pairs["missed_bytes"].sum()
    edges["duration_mean"] = pairs["duration"].mean()
    edges["duration_max"] = pairs["duration"].max()
    keys = [data["src_ip"], data["dst_ip"]]
    for column, values in categories.items():
        known = data[column].where(data[column].isin(values), "other")
        counts = pd.crosstab(keys, known).reindex(columns=[*values, "other"], fill_value=0)
        edges = edges.join(counts.add_prefix(f"{column}="))
    return edges.reset_index()


def build_graph(data: pd.DataFrame, categories: dict[str, list[str]]) -> nx.DiGraph:
    """Return the directed graph with edge attributes and the ten node features."""
    edges = edge_table(data, categories)
    graph = nx.from_pandas_edgelist(edges, "src_ip", "dst_ip", edge_attr=True,
                                    create_using=nx.DiGraph)
    # Every connection counts once for its source and once for its destination.
    ends = pd.concat([data.assign(ip=data["src_ip"]), data.assign(ip=data["dst_ip"])])
    per_device = ends.groupby("ip")
    totals = per_device[VOLUMES].sum()
    flows, durations = per_device.size(), per_device["duration"].mean()
    for index, ip in enumerate(sorted(graph)):
        graph.nodes[ip].update(
            index=index,
            in_degree=graph.in_degree(ip),
            out_degree=graph.out_degree(ip),
            unique_peers=len(set(graph.pred[ip]) | set(graph.succ[ip])),
            flow_count=int(flows[ip]),
            **{f"{column}_total": int(totals.at[ip, column]) for column in VOLUMES},
            mean_duration=float(durations[ip]),
            is_internal=is_internal(ip),
        )
    return graph


def node_table(graph: nx.DiGraph) -> pd.DataFrame:
    nodes = pd.DataFrame.from_dict(dict(graph.nodes(data=True)), orient="index")
    nodes = nodes.rename_axis("ip").reset_index().sort_values("index")
    return nodes[["index", "ip", *NODE_FEATURES]]


def describe(graph: nx.DiGraph, data: pd.DataFrame) -> dict:
    components = sorted(map(len, nx.weakly_connected_components(graph)), reverse=True)
    return {
        "connections": len(data),
        "nodes": graph.number_of_nodes(),
        "internal_nodes": sum(value for _, value in graph.nodes(data="is_internal")),
        "directed_edges": graph.number_of_edges(),
        "density": round(nx.density(graph), 4),
        "component_sizes": components,
        "average_clustering": round(nx.average_clustering(graph.to_undirected()), 3),
    }


def main() -> None:
    folder = ROOT / "data/graphs"
    folder.mkdir(parents=True, exist_ok=True)
    categories = category_values(load_part("train"))
    report = {}
    for part in PARTS:
        data = load_part(part)
        graph = build_graph(data, categories)
        node_table(graph).to_csv(folder / f"{part}_nodes.csv", index=False)
        edge_table(data, categories).to_csv(folder / f"{part}_edges.csv", index=False)
        report[part] = describe(graph, data)
    (ROOT / "reports/graph_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
