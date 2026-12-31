# GraphShield Multiclass

Data preparation for the multiclass version of the graduation project
**IoT Network Monitoring Tool Using Graph Neural Networks (GNN)**. The goal is to name
the type of each connection (normal or one of nine attacks), not only to flag it.

## Status

| Step | State |
|---|---|
| Cleaning and 70/15/15 split | Done |
| Communication graph and node features with NetworkX | Done |
| GAT training, with GCN and rule-based baselines | Planned |

No model has been trained in this repository.

## Structure

```
data/raw/      original file (not uploaded, see below)
data/splits/   train.csv, val.csv, test.csv
data/graphs/   nodes and edges of the graph of each part
src/           cleaning.py, split.py, graph.py, draw_graph.py
reports/       split and graph summaries, picture of the training graph
tests/         checks on the saved split and the graphs
```

## Dataset

The source is `train_test_network.csv` from the Train_Test_datasets folder of
[TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) (UNSW Canberra):
211,043 connections and 44 columns. Despite its name, it is one file that is not
divided into training and test parts. It has no timestamp column.

SHA-256 of the file used:
`26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974`

## Cleaning

| Step | Rows removed |
|---|---:|
| A device connected to itself | 16,600 |
| Multicast destination or source | 5,305 |
| Broadcast destination or source | 1,727 |
| Exact duplicates | 12,663 |
| **Rows kept** | **174,748** |

A dash (`-`) is the Zeek mark for "not applicable" and is kept. Extreme values are kept too.
Scaling and encoding belong to the training step and must be fitted on `train.csv` only.

## Split

Each traffic type is split 70/15/15 on its own (seed 42). Connections that differ only in
`src_port` always go to the same part, so near-copies of training rows never reach the
validation or test part.

| Type | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| normal | 18,428 | 3,949 | 3,949 | 26,326 |
| backdoor | 13,097 | 2,807 | 2,807 | 18,711 |
| ddos | 13,995 | 2,999 | 2,999 | 19,993 |
| dos | 13,294 | 2,849 | 2,849 | 18,992 |
| injection | 13,969 | 2,994 | 2,993 | 19,956 |
| mitm | 725 | 156 | 156 | 1,037 |
| password | 13,902 | 2,980 | 2,979 | 19,861 |
| ransomware | 10,314 | 2,211 | 2,210 | 14,735 |
| scanning | 14,000 | 3,000 | 3,000 | 20,000 |
| xss | 10,595 | 2,271 | 2,271 | 15,137 |
| **Total** | **122,319** | **26,216** | **26,213** | **174,748** |

## Communication graph

Each part has its own graph, built only from its own connections. A node is an IP address. A
directed edge groups all connections sent from one address to another.

| Part | Connections | Nodes | Directed edges | Components |
|---|---:|---:|---:|---:|
| Train | 122,319 | 679 | 850 | 4 |
| Val | 26,216 | 361 | 443 | 5 |
| Test | 26,213 | 347 | 434 | 5 |

`*_nodes.csv` holds ten features for each device, and `*_edges.csv` holds the totals, averages and
category counts of each edge. The values are not scaled, and the files contain no traffic type.
The IP addresses in them only identify nodes and are not features.

![Communication graph of the training part](reports/training_graph.png)

Red marks devices that are suspicious by the true labels. It is not a model result.

## Note: graph connectivity (open point)

With IP addresses as nodes and connections as edges, the graph of the full cleaned data has
**4 separate components**:

| Component | Addresses | Connections | Types |
|---|---:|---:|---|
| 1 (IPv4) | 592 | 173,236 | all ten types |
| 2 (IPv6) | 141 | 1,440 | normal only |
| 3 (IPv6) | 17 | 67 | normal only |
| 4 (IPv6) | 4 | 5 | normal only |

The three small components contain only IPv6 addresses. No connection in the data links an
IPv6 address to an IPv4 address, so they stay separate.

**Current decision:** the IPv6 connections are kept. **If one connected graph is needed later,**
removing them (1,512 connections, 0.9%, all normal) leaves a single component in the full data
and in each of the three parts, without removing any attack and without adding artificial edges.

## Run

```
pip install -r requirements.txt
python src/split.py        # needs data/raw/train_test_network.csv
python src/graph.py        # builds the three graphs from data/splits
python src/draw_graph.py   # draws the training graph
python -m pytest           # checks the saved split and graph files
```

## Rules for later steps

- Do not use `src_ip`, `dst_ip` or `src_port` as model features. Ten machines launched the
  attacks, so a model could memorise their addresses instead of learning behaviour.
- Choose settings on `val.csv`. Use `test.csv` once, at the end.
- `mitm` has few connections (156 in test), so its result needs careful wording.
