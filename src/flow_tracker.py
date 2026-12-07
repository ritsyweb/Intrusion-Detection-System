"""
flow_tracker.py

Aggregates raw packets into per-flow state and computes a CICIDS2017-style
feature vector, so the live sniffer feeds the model features that actually
match what it was trained on (instead of the old 2-feature stub).

A "flow" = one 5-tuple conversation: (src_ip, src_port, dst_ip, dst_port, proto).
Direction is defined relative to whichever side sent the FIRST packet of the
flow ("forward" = that side, "backward" = the reply side).

DESIGN NOTE (say this in your viva):
This computes features from the flow SO FAR, updated on every packet, rather
than waiting for the flow to end. That's a deliberate real-time-detection
tradeoff: CICFlowMeter (offline) waits for flow completion/timeout for the
most accurate stats; an online IDS can't wait — it needs to score traffic as
it arrives. Numbers will differ slightly from an offline CICFlowMeter run on
the same traffic, but the model sees traffic in the same *shape* it was
trained on, which is what actually matters for it to work.

DOCUMENTED SIMPLIFICATION: Bulk-transfer features (Fwd/Bwd Avg Bytes/Bulk,
Avg Packets/Bulk, Avg Bulk Rate) and Active/Idle period features are zero-
filled. Computing these correctly requires bulk/idle-threshold windowing
logic (CICFlowMeter's definitions) that isn't worth the time cost against a
2-week deadline. State this explicitly in your report as a known limitation,
not as an oversight.
"""

import time
import statistics
from collections import defaultdict

FLOW_TIMEOUT = 120  # seconds of inactivity after which a flow entry is dropped


def _flow_key(src_ip, src_port, dst_ip, dst_port, proto):
    """Direction-agnostic key: same key for both directions of one conversation."""
    a = (src_ip, src_port)
    b = (dst_ip, dst_port)
    endpoints = tuple(sorted([a, b]))
    return (endpoints[0], endpoints[1], proto)


def _safe_mean(lst):
    return statistics.mean(lst) if lst else 0


def _safe_std(lst):
    return statistics.pstdev(lst) if len(lst) > 1 else 0


def _safe_max(lst):
    return max(lst) if lst else 0


def _safe_min(lst):
    return min(lst) if lst else 0


def _iat_stats(times):
    """Inter-arrival-time stats: total, mean, std, max, min gap between consecutive timestamps."""
    if len(times) < 2:
        return 0, 0, 0, 0, 0
    times = sorted(times)
    iats = [t2 - t1 for t1, t2 in zip(times[:-1], times[1:])]
    total = sum(iats)
    return total, total / len(iats), _safe_std(iats), max(iats), min(iats)


class Flow:
    def __init__(self, key, orig_src, dst_port, proto, ts):
        self.key = key
        self.orig_src = orig_src      # ip of whoever sent the first packet -> defines "fwd"
        self.dst_port = dst_port
        self.proto = proto
        self.start_time = ts
        self.last_time = ts

        self.fwd_sizes, self.bwd_sizes = [], []
        self.fwd_times, self.bwd_times = [], []
        self.fwd_header_lens, self.bwd_header_lens = [], []
        self.fwd_psh = self.bwd_psh = 0
        self.fwd_urg = self.bwd_urg = 0
        self.flag_counts = defaultdict(int)
        self.init_win_fwd = None
        self.init_win_bwd = None
        self.act_data_pkt_fwd = 0
        self.min_seg_size_fwd = None

    def add_packet(self, src_ip, size, header_len, flags, tcp_window, payload_len, ts):
        direction = "fwd" if src_ip == self.orig_src else "bwd"

        if direction == "fwd":
            self.fwd_sizes.append(size)
            self.fwd_times.append(ts)
            self.fwd_header_lens.append(header_len)
            if payload_len > 0:
                self.act_data_pkt_fwd += 1
            if self.init_win_fwd is None and tcp_window is not None:
                self.init_win_fwd = tcp_window
            if self.min_seg_size_fwd is None or header_len < self.min_seg_size_fwd:
                self.min_seg_size_fwd = header_len
            if "P" in flags:
                self.fwd_psh += 1
            if "U" in flags:
                self.fwd_urg += 1
        else:
            self.bwd_sizes.append(size)
            self.bwd_times.append(ts)
            self.bwd_header_lens.append(header_len)
            if self.init_win_bwd is None and tcp_window is not None:
                self.init_win_bwd = tcp_window
            if "P" in flags:
                self.bwd_psh += 1
            if "U" in flags:
                self.bwd_urg += 1

        for f, name in [("F", "FIN"), ("S", "SYN"), ("R", "RST"), ("P", "PSH"),
                         ("A", "ACK"), ("U", "URG"), ("E", "ECE"), ("C", "CWR")]:
            if f in flags:
                self.flag_counts[name] += 1

        self.last_time = ts

    def compute_features(self, feature_names):
        duration = max(self.last_time - self.start_time, 1e-6)
        all_sizes = self.fwd_sizes + self.bwd_sizes
        all_times = self.fwd_times + self.bwd_times

        flow_iat_total, flow_iat_mean, flow_iat_std, flow_iat_max, flow_iat_min = _iat_stats(all_times)
        fwd_iat_total, fwd_iat_mean, fwd_iat_std, fwd_iat_max, fwd_iat_min = _iat_stats(self.fwd_times)
        bwd_iat_total, bwd_iat_mean, bwd_iat_std, bwd_iat_max, bwd_iat_min = _iat_stats(self.bwd_times)

        total_fwd_bytes = sum(self.fwd_sizes)
        total_bwd_bytes = sum(self.bwd_sizes)
        std_all = _safe_std(all_sizes)

        feats = {
            "Destination Port": self.dst_port,
            "Flow Duration": duration,
            "Total Fwd Packets": len(self.fwd_sizes),
            "Total Backward Packets": len(self.bwd_sizes),
            "Total Length of Fwd Packets": total_fwd_bytes,
            "Total Length of Bwd Packets": total_bwd_bytes,
            "Fwd Packet Length Max": _safe_max(self.fwd_sizes),
            "Fwd Packet Length Min": _safe_min(self.fwd_sizes),
            "Fwd Packet Length Mean": _safe_mean(self.fwd_sizes),
            "Fwd Packet Length Std": _safe_std(self.fwd_sizes),
            "Bwd Packet Length Max": _safe_max(self.bwd_sizes),
            "Bwd Packet Length Min": _safe_min(self.bwd_sizes),
            "Bwd Packet Length Mean": _safe_mean(self.bwd_sizes),
            "Bwd Packet Length Std": _safe_std(self.bwd_sizes),
            "Flow Bytes/s": (total_fwd_bytes + total_bwd_bytes) / duration,
            "Flow Packets/s": (len(self.fwd_sizes) + len(self.bwd_sizes)) / duration,
            "Flow IAT Mean": flow_iat_mean, "Flow IAT Std": flow_iat_std,
            "Flow IAT Max": flow_iat_max, "Flow IAT Min": flow_iat_min,
            "Fwd IAT Total": fwd_iat_total, "Fwd IAT Mean": fwd_iat_mean,
            "Fwd IAT Std": fwd_iat_std, "Fwd IAT Max": fwd_iat_max, "Fwd IAT Min": fwd_iat_min,
            "Bwd IAT Total": bwd_iat_total, "Bwd IAT Mean": bwd_iat_mean,
            "Bwd IAT Std": bwd_iat_std, "Bwd IAT Max": bwd_iat_max, "Bwd IAT Min": bwd_iat_min,
            "Fwd PSH Flags": self.fwd_psh, "Bwd PSH Flags": self.bwd_psh,
            "Fwd URG Flags": self.fwd_urg, "Bwd URG Flags": self.bwd_urg,
            "Fwd Header Length": sum(self.fwd_header_lens),
            "Bwd Header Length": sum(self.bwd_header_lens),
            "Fwd Packets/s": len(self.fwd_sizes) / duration,
            "Bwd Packets/s": len(self.bwd_sizes) / duration,
            "Min Packet Length": _safe_min(all_sizes),
            "Max Packet Length": _safe_max(all_sizes),
            "Packet Length Mean": _safe_mean(all_sizes),
            "Packet Length Std": std_all,
            "Packet Length Variance": std_all ** 2,
            "FIN Flag Count": self.flag_counts["FIN"],
            "SYN Flag Count": self.flag_counts["SYN"],
            "RST Flag Count": self.flag_counts["RST"],
            "PSH Flag Count": self.flag_counts["PSH"],
            "ACK Flag Count": self.flag_counts["ACK"],
            "URG Flag Count": self.flag_counts["URG"],
            "CWE Flag Count": self.flag_counts["CWR"],
            "ECE Flag Count": self.flag_counts["ECE"],
            "Down/Up Ratio": (len(self.bwd_sizes) / len(self.fwd_sizes)) if self.fwd_sizes else 0,
            "Average Packet Size": _safe_mean(all_sizes),
            "Avg Fwd Segment Size": _safe_mean(self.fwd_sizes),
            "Avg Bwd Segment Size": _safe_mean(self.bwd_sizes),
            "Fwd Header Length.1": sum(self.fwd_header_lens),  # known CICFlowMeter duplicate column
            "Init_Win_bytes_forward": self.init_win_fwd or 0,
            "Init_Win_bytes_backward": self.init_win_bwd or 0,
            "act_data_pkt_fwd": self.act_data_pkt_fwd,
            "min_seg_size_forward": self.min_seg_size_fwd or 0,
            "Subflow Fwd Packets": len(self.fwd_sizes),
            "Subflow Fwd Bytes": total_fwd_bytes,
            "Subflow Bwd Packets": len(self.bwd_sizes),
            "Subflow Bwd Bytes": total_bwd_bytes,
        }

        # Anything not computed above (bulk + active/idle features) -> zero-filled, documented simplification.
        for col in feature_names:
            if col not in feats:
                feats[col] = 0

        return feats


class FlowTracker:
    """Holds all active flows and updates them as packets arrive."""

    def __init__(self):
        self.flows = {}

    def _cleanup(self, now):
        dead = [k for k, f in self.flows.items() if now - f.last_time > FLOW_TIMEOUT]
        for k in dead:
            del self.flows[k]

    def process_packet(self, packet):
        """
        Feed one Scapy packet in. Returns (flow_key, Flow) for the flow this
        packet belongs to, or None if the packet isn't IP traffic.
        """
        if not packet.haslayer("IP"):
            return None

        ts = time.time()
        ip = packet["IP"]
        src_ip, dst_ip = ip.src, ip.dst
        proto = ip.proto  # 6=TCP, 17=UDP

        if packet.haslayer("TCP"):
            l4 = packet["TCP"]
            src_port, dst_port = int(l4.sport), int(l4.dport)
            flags = str(l4.flags)
            tcp_window = int(l4.window)
            header_len = int(l4.dataofs) * 4 if l4.dataofs else 20
            payload_len = len(bytes(l4.payload))
        elif packet.haslayer("UDP"):
            l4 = packet["UDP"]
            src_port, dst_port = int(l4.sport), int(l4.dport)
            flags = ""
            tcp_window = None
            header_len = 8
            payload_len = len(bytes(l4.payload))
        else:
            src_port, dst_port = 0, 0
            flags = ""
            tcp_window = None
            header_len = 0
            payload_len = 0

        size = len(packet)
        key = _flow_key(src_ip, src_port, dst_ip, dst_port, proto)

        if key not in self.flows:
            self.flows[key] = Flow(key, orig_src=src_ip, dst_port=dst_port, proto=proto, ts=ts)

        flow = self.flows[key]
        flow.add_packet(src_ip, size, header_len, flags, tcp_window, payload_len, ts)

        if len(self.flows) % 200 == 0:
            self._cleanup(ts)

        return key, flow