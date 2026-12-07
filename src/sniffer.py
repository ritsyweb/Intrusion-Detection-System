from scapy.all import sniff
from detect import predict, feature_names
from flow_tracker import FlowTracker

import os
import time
import json
from collections import defaultdict


# ============================================================
# PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LOG_DIR = os.path.join(BASE_DIR, "logs")

LOG_FILE = os.path.join(
    LOG_DIR,
    "alerts.log"
)

JSON_LOG_FILE = os.path.join(
    LOG_DIR,
    "alerts.jsonl"
)


# ============================================================
# CREATE LOG DIRECTORY
# ============================================================

os.makedirs(LOG_DIR, exist_ok=True)


# ============================================================
# CREATE LOG FILES
# ============================================================

if not os.path.exists(LOG_FILE):

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(
            "============================================================\n"
        )
        f.write(
            "NETWORK INTRUSION DETECTION SYSTEM\n"
        )
        f.write(
            "ALERT LOG\n"
        )
        f.write(
            "============================================================\n"
        )


if not os.path.exists(JSON_LOG_FILE):

    with open(JSON_LOG_FILE, "w", encoding="utf-8") as f:
        pass


# ============================================================
# FLOW TRACKER
# ============================================================

tracker = FlowTracker()


# ============================================================
# LOG FUNCTIONS
# ============================================================

def log_alert(message):

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(message + "\n")


def log_json(alert_data):

    with open(
        JSON_LOG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(alert_data) + "\n"
        )


# ============================================================
# DETECTION STATE
# ============================================================

packet_count = defaultdict(int)

start_time = time.time()

last_rule_alert = {}

last_ml_alert = {}

MIN_FLOW_PACKETS = 5

ML_ALERT_COOLDOWN = 10

RULE_ALERT_COOLDOWN = 10

PACKET_RATE_WINDOW = 5

HIGH_PACKET_RATE_THRESHOLD = 100


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 60)
print("NETWORK INTRUSION DETECTION SYSTEM")
print("LIVE NETWORK MONITOR")
print("=" * 60)

print("IDS model loaded.")
print(f"Features: {len(feature_names)}")
print("Starting IDS Sniffer...")
print("Run as Administrator/root if required.")
print(f"Minimum flow packets: {MIN_FLOW_PACKETS}")
print(f"ML alert cooldown: {ML_ALERT_COOLDOWN}s")
print(f"Rule alert cooldown: {RULE_ALERT_COOLDOWN}s")
print(f"Packet-rate window: {PACKET_RATE_WINDOW}s")
print(f"High packet-rate threshold: {HIGH_PACKET_RATE_THRESHOLD}")
print("=" * 60)
print()


# ============================================================
# MAIN PACKET PROCESSOR
# ============================================================

def process_packet(packet):

    global start_time

    try:

        # ====================================================
        # IP CHECK
        # ====================================================

        if not packet.haslayer("IP"):
            return

        src_ip = packet["IP"].src

        current_time = time.time()

        # ====================================================
        # RESET PACKET RATE WINDOW
        # ====================================================

        if current_time - start_time >= PACKET_RATE_WINDOW:

            packet_count.clear()

            start_time = current_time

        # ====================================================
        # PACKET RATE TRACKING
        # ====================================================

        packet_count[src_ip] += 1

        # ====================================================
        # RULE-BASED HIGH PACKET RATE DETECTION
        # ====================================================

        if packet_count[src_ip] > HIGH_PACKET_RATE_THRESHOLD:

            if (
                src_ip not in last_rule_alert
                or
                current_time - last_rule_alert[src_ip]
                >= RULE_ALERT_COOLDOWN
            ):

                packet_rate = packet_count[src_ip]

                message = (
                    f"RULE ALERT | "
                    f"Type=High Packet Rate | "
                    f"Source={src_ip} | "
                    f"Packets={packet_rate} | "
                    f"Window={PACKET_RATE_WINDOW}s | "
                    f"Severity=HIGH"
                )

                print("\n" + message)

                # TEXT LOG
                log_alert(message)

                # JSON LOG
                log_json({
                    "detection_method": "RULE",
                    "attack_type": "High Packet Rate",
                    "source_ip": src_ip,
                    "packets": packet_rate,
                    "window_seconds": PACKET_RATE_WINDOW,
                    "severity": "HIGH",
                    "timestamp": time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                })

                last_rule_alert[src_ip] = current_time

        # ====================================================
        # FLOW TRACKING
        # ====================================================

        result_pair = tracker.process_packet(packet)

        if result_pair is None:
            return

        flow_key, flow = result_pair

        # ====================================================
        # FLOW MATURITY
        # ====================================================

        total_packets = (
            len(flow.fwd_sizes)
            +
            len(flow.bwd_sizes)
        )

        if total_packets < MIN_FLOW_PACKETS:

            print(
                f"Monitoring... "
                f"Active IPs: {len(packet_count)} "
                f"| Flow packets: {total_packets}",
                end="\r",
                flush=True
            )

            return

        # ====================================================
        # FEATURE GENERATION
        # ====================================================

        features_dict = flow.compute_features(
            feature_names
        )

        # ====================================================
        # MACHINE LEARNING PREDICTION
        # ====================================================

        prediction = predict(
            features_dict
        )

        class_id = prediction["class_id"]

        label = prediction["label"]

        confidence = prediction["confidence"]

        # ====================================================
        # BENIGN
        # ====================================================

        if class_id == 0:

            print(
                f"Monitoring... "
                f"Active IPs: {len(packet_count)} "
                f"| Flow packets: {total_packets} "
                f"| Status: BENIGN     ",
                end="\r",
                flush=True
            )

            return

        # ====================================================
        # ML ATTACK DETECTION
        # ====================================================

        alert_key = (
            flow_key,
            label
        )

        if (
            alert_key not in last_ml_alert
            or
            current_time - last_ml_alert[alert_key]
            >= ML_ALERT_COOLDOWN
        ):

            # ------------------------------------------------
            # SEVERITY
            # ------------------------------------------------

            critical_attacks = {
                "DDoS",
                "DoS Hulk",
                "DoS GoldenEye",
                "Heartbleed",
                "Infiltration"
            }

            high_attacks = {
                "DoS slowloris",
                "DoS Slowhttptest",
                "Bot",
                "FTP-Patator",
                "SSH-Patator"
            }

            if label in critical_attacks:

                severity = "CRITICAL"

            elif label in high_attacks:

                severity = "HIGH"

            else:

                severity = "MEDIUM"

            # ------------------------------------------------
            # TEXT ALERT
            # ------------------------------------------------

            message = (
                f"ML ALERT | "
                f"Attack={label} | "
                f"Source={src_ip} | "
                f"DstPort={flow.dst_port} | "
                f"Confidence={confidence * 100:.2f}% | "
                f"Packets={total_packets} | "
                f"Severity={severity}"
            )

            print("\n" + message)

            log_alert(message)

            # ------------------------------------------------
            # JSON ALERT
            # ------------------------------------------------

            log_json({
                "detection_method": "ML",
                "attack_type": label,
                "class_id": int(class_id),
                "source_ip": src_ip,
                "destination_port": int(flow.dst_port),
                "confidence": float(confidence),
                "confidence_percent": round(
                    confidence * 100,
                    2
                ),
                "packets": total_packets,
                "severity": severity,
                "timestamp": time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            })

            last_ml_alert[alert_key] = current_time

        # ====================================================
        # STATUS
        # ====================================================

        print(
            f"Monitoring... "
            f"Active IPs: {len(packet_count)} "
            f"| Flow packets: {total_packets} "
            f"| Detection: {label} "
            f"| Confidence: {confidence * 100:.1f}%     ",
            end="\r",
            flush=True
        )

    except Exception as e:

        print(
            "\nError:",
            e
        )


# ============================================================
# START SNIFFING
# ============================================================

sniff(
    prn=process_packet,
    store=0
)