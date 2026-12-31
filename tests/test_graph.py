"""Checks on the communication graphs. Run from the repository root: python -m pytest"""
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graph import (NODE_FEATURES, PARTS, build_graph, category_values,  # noqa: E402
                   load_part, node_table)


@pytest.fixture(scope="module", params=PARTS)
def built(request):
    data = load_part(request.param)
    return request.param, data, build_graph(data, category_values(load_part("train")))


def test_nodes_and_edges_match_the_connections(built):
    _, data, graph = built
    assert set(graph) == set(data["src_ip"]) | set(data["dst_ip"])
    assert set(graph.edges) == set(zip(data["src_ip"], data["dst_ip"]))
    assert nx.number_of_selfloops(graph) == 0


def test_no_connection_or_byte_is_lost(built):
    _, data, graph = built
    assert sum(n for *_, n in graph.edges(data="connections")) == len(data)
    assert sum(n for *_, n in graph.edges(data="src_bytes_sum")) == data["src_bytes"].sum()
    for prefix in ("proto=", "conn_state=", "service="):
        total = sum(v for *_, d in graph.edges(data=True) for k, v in d.items() if k.startswith(prefix))
        assert total == len(data)


def test_node_features_are_complete_and_correct(built):
    _, data, graph = built
    nodes = node_table(graph).set_index("ip")
    assert not nodes[NODE_FEATURES].isna().any().any()
    ip = data["src_ip"].iloc[0]
    rows = data[(data["src_ip"] == ip) | (data["dst_ip"] == ip)]
    assert nodes.at[ip, "flow_count"] == len(rows)
    assert nodes.at[ip, "src_bytes_total"] == rows["src_bytes"].sum()
    assert nodes.at[ip, "mean_duration"] == pytest.approx(rows["duration"].mean())
    assert nodes.at[ip, "out_degree"] == data.loc[data["src_ip"] == ip, "dst_ip"].nunique()


def test_saved_files_match_and_hold_no_label(built):
    part, _, graph = built
    nodes = pd.read_csv(ROOT / f"data/graphs/{part}_nodes.csv")
    edges = pd.read_csv(ROOT / f"data/graphs/{part}_edges.csv")
    assert (len(nodes), len(edges)) == (graph.number_of_nodes(), graph.number_of_edges())
    assert not {"type", "label"} & (set(nodes) | set(edges))
