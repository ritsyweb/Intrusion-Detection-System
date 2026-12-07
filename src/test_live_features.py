from scapy.all import IP, TCP
from flow_tracker import FlowTracker
from detect import feature_names, predict


print("=" * 60)
print("LIVE FEATURE COMPATIBILITY TEST")
print("=" * 60)

tracker = FlowTracker()

# ------------------------------------------------------------
# Create a small synthetic TCP flow
# ------------------------------------------------------------

packets = [
    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=50000, dport=80, flags="S"),

    IP(src="192.168.1.20", dst="192.168.1.10") /
    TCP(sport=80, dport=50000, flags="SA"),

    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=50000, dport=80, flags="A") /
    ("GET / HTTP/1.1\r\nHost: test\r\n\r\n"),

    IP(src="192.168.1.20", dst="192.168.1.10") /
    TCP(sport=80, dport=50000, flags="PA") /
    ("HTTP/1.1 200 OK\r\n"),

    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=50000, dport=80, flags="FA"),
]


# ------------------------------------------------------------
# Feed packets into FlowTracker
# ------------------------------------------------------------

flow = None

for packet in packets:

    result = tracker.process_packet(packet)

    if result is not None:
        flow_key, flow = result


if flow is None:

    print("\nERROR: No flow was created.")
    raise SystemExit(1)


# ------------------------------------------------------------
# Generate features
# ------------------------------------------------------------

features = flow.compute_features(feature_names)


# ------------------------------------------------------------
# Feature validation
# ------------------------------------------------------------

print("\nFeature validation")
print("-" * 60)

print("Expected features :", len(feature_names))
print("Generated features:", len(features))

missing = [
    feature
    for feature in feature_names
    if feature not in features
]

extra = [
    feature
    for feature in features
    if feature not in feature_names
]

print("Missing:", len(missing))
print("Extra:  ", len(extra))


if missing:

    print("\nMissing features:")

    for feature in missing:
        print(" -", feature)


if extra:

    print("\nUnexpected features:")

    for feature in extra:
        print(" -", feature)


# ------------------------------------------------------------
# Display features
# ------------------------------------------------------------

print("\nGenerated feature vector")
print("-" * 60)

for index, feature in enumerate(feature_names, start=1):

    value = features.get(feature, 0)

    print(
        f"{index:02d}. "
        f"{feature:<40} "
        f"{value}"
    )


# ------------------------------------------------------------
# Find zero-valued features
# ------------------------------------------------------------

zero_features = [
    feature
    for feature in feature_names
    if features.get(feature, 0) == 0
]

print("\nZero-valued features")
print("-" * 60)

print(
    f"{len(zero_features)} / {len(feature_names)} "
    f"features are zero."
)

for feature in zero_features:

    print(" -", feature)


# ------------------------------------------------------------
# ML prediction
# ------------------------------------------------------------

print("\nML prediction")
print("-" * 60)

prediction = predict(features)

print("Class ID :", prediction["class_id"])
print("Label    :", prediction["label"])
print(
    "Confidence:",
    f"{prediction['confidence'] * 100:.2f}%"
)


print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)