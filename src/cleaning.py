"""Load and clean the TON_IoT Train_Test_Network file.

Steps, in order:
1. Check the columns, the traffic types and the labels.
2. Remove rows that are not a connection between two devices: broadcast, multicast,
   link-local, loopback and unspecified addresses, and a device talking to itself.
   These are the same rules that the GraphShield graph pipeline applies.
3. Remove exact duplicate rows.

A dash (-) in the Zeek columns means "not applicable", not a missing value, so it is kept.
No feature is scaled or encoded here. That must happen after the split, using the
training part only.
"""
from ipaddress import ip_address
from pathlib import Path

import pandas as pd

CLASSES = ["normal", "backdoor", "ddos", "dos", "injection", "mitm",
           "password", "ransomware", "scanning", "xss"]
REQUIRED = ["src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration",
            "src_bytes", "dst_bytes", "conn_state", "missed_bytes", "src_pkts",
            "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "label", "type"]


INTERNAL_BROADCAST = {"192.168.1.255", "255.255.255.255"}


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV and stop with a clear message if it is not the expected file."""
    data = pd.read_csv(path, low_memory=False)
    missing = [column for column in REQUIRED if column not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if data[REQUIRED].isna().any().any():
        raise ValueError("The required columns contain empty values")
    unknown = set(data["type"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown traffic types: {sorted(unknown)}")
    if not ((data["type"] != "normal").astype(int) == data["label"]).all():
        raise ValueError("The label column does not agree with the type column")
    return data


def address_kind(address: str) -> str:
    """Return "device", or the reason why the address cannot be a device."""
    if address in INTERNAL_BROADCAST:
        return "broadcast"
    parsed = ip_address(address)
    if parsed.is_multicast:
        return "multicast"
    if parsed.is_link_local:
        return "link_local"
    if parsed.is_loopback or parsed.is_unspecified:
        return "loopback_or_unspecified"
    return "device"


def removal_reason(data: pd.DataFrame) -> pd.Series:
    """Say why each row is removed. Rows to keep get an empty string."""
    kinds = {ip: address_kind(ip) for ip in pd.unique(data[["src_ip", "dst_ip"]].to_numpy().ravel())}
    source, target = data["src_ip"].map(kinds), data["dst_ip"].map(kinds)
    reason = target.where(target != "device", source)
    reason = reason.mask(reason == "device", "")
    return reason.mask((reason == "") & (data["src_ip"] == data["dst_ip"]), "self_connection")


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of every row that is repeated exactly."""
    return data.drop_duplicates().reset_index(drop=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply every cleaning step and report how many rows each one removed."""
    reason = removal_reason(raw)
    devices = raw[reason == ""]
    data = remove_duplicates(devices)
    report = {
        "raw_rows": len(raw),
        "removed_not_between_two_devices": {
            str(k): int(v) for k, v in reason[reason != ""].value_counts().items()},
        "removed_exact_duplicates": len(devices) - len(data),
        "clean_rows": len(data),
        "clean_rows_per_type": {name: int((data["type"] == name).sum()) for name in CLASSES},
        "raw_rows_per_type": {name: int((raw["type"] == name).sum()) for name in CLASSES},
    }
    return data, report
