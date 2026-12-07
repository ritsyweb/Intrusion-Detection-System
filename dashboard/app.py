import os
import json
from datetime import datetime
from collections import Counter

from flask import Flask, jsonify, render_template_string


# ============================================================
# FLASK SETUP
# ============================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

JSON_LOG_FILE = os.path.join(
    BASE_DIR,
    "logs",
    "alerts.jsonl"
)


# ============================================================
# DASHBOARD HTML
# ============================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>IDS Security Dashboard</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #070b14;
    color: #e6edf7;
    font-family: Arial, Helvetica, sans-serif;
}

.container {
    width: 94%;
    max-width: 1500px;
    margin: auto;
    padding: 24px 0 40px;
}

/* =========================================================
   HEADER
========================================================= */

.header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 28px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.shield {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: #111827;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
    border: 1px solid #1f2937;
}

.title h1 {
    margin: 0;
    font-size: 24px;
}

.title p {
    margin: 5px 0 0;
    color: #8b98ab;
    font-size: 13px;
}

.live {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 9px 15px;
    border-radius: 30px;
    background: #0d1b15;
    border: 1px solid #173d2b;
    color: #52d68b;
    font-size: 13px;
    font-weight: bold;
}

.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #35d47c;
    box-shadow: 0 0 10px #35d47c;
}

/* =========================================================
   CARDS
========================================================= */

.cards {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 18px;
}

.card {
    background: #0c111d;
    border: 1px solid #1b2535;
    border-radius: 14px;
    padding: 20px;
}

.card-label {
    color: #8491a5;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: .8px;
}

.card-value {
    margin-top: 10px;
    font-size: 28px;
    font-weight: bold;
}

.card-small {
    margin-top: 5px;
    color: #69778b;
    font-size: 12px;
}

/* =========================================================
   GRID
========================================================= */

.grid {
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: 18px;
    margin-bottom: 18px;
}

.panel {
    background: #0c111d;
    border: 1px solid #1b2535;
    border-radius: 14px;
    padding: 20px;
}

.panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
}

.panel-title {
    font-size: 15px;
    font-weight: bold;
}

.panel-subtitle {
    color: #6e7c90;
    font-size: 12px;
}

.chart-container {
    height: 280px;
}

/* =========================================================
   SYSTEM STATUS
========================================================= */

.status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 0;
    border-bottom: 1px solid #182131;
}

.status-row:last-child {
    border-bottom: none;
}

.status-name {
    color: #9ba7b8;
    font-size: 13px;
}

.status-value {
    font-size: 12px;
    font-weight: bold;
}

.ok {
    color: #4bd485;
}

.neutral {
    color: #8bb4ff;
}

/* =========================================================
   ALERTS TABLE
========================================================= */

.alerts-panel {
    margin-top: 18px;
}

.table-wrapper {
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th {
    text-align: left;
    color: #66758a;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: .7px;
    padding: 12px 10px;
    border-bottom: 1px solid #202a3a;
}

td {
    padding: 13px 10px;
    border-bottom: 1px solid #151e2c;
    font-size: 12px;
    color: #bdc8d7;
}

tr:hover {
    background: #101725;
}

.badge {
    padding: 5px 9px;
    border-radius: 5px;
    font-size: 10px;
    font-weight: bold;
}

.badge-rule {
    background: #30240e;
    color: #f2b94b;
}

.badge-ml {
    background: #261633;
    color: #c084fc;
}

.badge-high {
    color: #ff6b6b;
}

.badge-medium {
    color: #f2b94b;
}

.badge-low {
    color: #54d98b;
}

.empty {
    text-align: center;
    padding: 35px;
    color: #657389;
}

/* =========================================================
   FOOTER
========================================================= */

.footer {
    text-align: center;
    color: #536176;
    font-size: 11px;
    margin-top: 25px;
}

/* =========================================================
   RESPONSIVE
========================================================= */

@media(max-width: 900px) {

    .cards {
        grid-template-columns: repeat(2, 1fr);
    }

    .grid {
        grid-template-columns: 1fr;
    }

}

@media(max-width: 550px) {

    .cards {
        grid-template-columns: 1fr;
    }

    .header {
        align-items: flex-start;
        gap: 15px;
        flex-direction: column;
    }

}

</style>

</head>


<body>

<div class="container">

    <!-- HEADER -->

    <div class="header">

        <div class="brand">

            <div class="shield">🛡️</div>

            <div class="title">

                <h1>Network Intrusion Detection System</h1>

                <p>Machine Learning Security Operations Dashboard</p>

            </div>

        </div>

        <div class="live">
            <span class="live-dot"></span>
            SYSTEM ONLINE
        </div>

    </div>


    <!-- KPI CARDS -->

    <div class="cards">

        <div class="card">

            <div class="card-label">
                Security Alerts
            </div>

            <div class="card-value" id="totalAlerts">
                0
            </div>

            <div class="card-small">
                Recorded detections
            </div>

        </div>


        <div class="card">

            <div class="card-label">
                ML Detections
            </div>

            <div class="card-value" id="mlAlerts">
                0
            </div>

            <div class="card-small">
                Machine learning alerts
            </div>

        </div>


        <div class="card">

            <div class="card-label">
                Rule Alerts
            </div>

            <div class="card-value" id="ruleAlerts">
                0
            </div>

            <div class="card-small">
                Signature/rate detections
            </div>

        </div>


        <div class="card">

            <div class="card-label">
                Model Accuracy
            </div>

            <div class="card-value">
                99.95%
            </div>

            <div class="card-small">
                CICIDS2017 evaluation
            </div>

        </div>

    </div>


    <!-- CHART + STATUS -->

    <div class="grid">

        <div class="panel">

            <div class="panel-header">

                <div>
                    <div class="panel-title">
                        Attack Distribution
                    </div>

                    <div class="panel-subtitle">
                        Detected attack categories
                    </div>
                </div>

            </div>

            <div class="chart-container">

                <canvas id="attackChart"></canvas>

            </div>

        </div>


        <div class="panel">

            <div class="panel-header">

                <div>
                    <div class="panel-title">
                        System Status
                    </div>

                    <div class="panel-subtitle">
                        IDS components
                    </div>
                </div>

            </div>


            <div class="status-row">

                <span class="status-name">
                    Network Sniffer
                </span>

                <span class="status-value ok">
                    ● RUNNING
                </span>

            </div>


            <div class="status-row">

                <span class="status-name">
                    ML Model
                </span>

                <span class="status-value ok">
                    ● LOADED
                </span>

            </div>


            <div class="status-row">

                <span class="status-name">
                    Feature Engine
                </span>

                <span class="status-value neutral">
                    78 / 78
                </span>

            </div>


            <div class="status-row">

                <span class="status-name">
                    Classification
                </span>

                <span class="status-value neutral">
                    15 CLASSES
                </span>

            </div>


            <div class="status-row">

                <span class="status-name">
                    Alert Logging
                </span>

                <span class="status-value ok">
                    ● ACTIVE
                </span>

            </div>


            <div class="status-row">

                <span class="status-name">
                    Dataset
                </span>

                <span class="status-value neutral">
                    CICIDS2017
                </span>

            </div>

        </div>

    </div>


    <!-- ALERT TABLE -->

    <div class="panel alerts-panel">

        <div class="panel-header">

            <div>

                <div class="panel-title">
                    Recent Security Alerts
                </div>

                <div class="panel-subtitle">
                    Live data from alerts.jsonl
                </div>

            </div>

            <div class="panel-subtitle" id="lastUpdate">
                Updating...
            </div>

        </div>


        <div class="table-wrapper">

            <table>

                <thead>

                    <tr>

                        <th>Time</th>
                        <th>Source IP</th>
                        <th>Attack Type</th>
                        <th>Method</th>
                        <th>Confidence</th>
                        <th>Packets</th>
                        <th>Severity</th>

                    </tr>

                </thead>

                <tbody id="alertsTable">

                    <tr>
                        <td colspan="7" class="empty">
                            Waiting for security alerts...
                        </td>
                    </tr>

                </tbody>

            </table>

        </div>

    </div>


    <div class="footer">

        Network Intrusion Detection System • Random Forest • CICIDS2017

    </div>

</div>


<script>

let attackChart = null;


/* =========================================================
   LOAD DATA
========================================================= */

async function loadDashboard() {

    try {

        const response = await fetch("/api/alerts");

        const data = await response.json();

        updateCards(data);

        updateChart(data);

        updateTable(data);

        document.getElementById("lastUpdate").textContent =
            "Updated " + new Date().toLocaleTimeString();

    }

    catch(error) {

        console.error("Dashboard update failed:", error);

    }

}


/* =========================================================
   CARDS
========================================================= */

function updateCards(data) {

    document.getElementById("totalAlerts").textContent =
        data.total;

    document.getElementById("mlAlerts").textContent =
        data.ml;

    document.getElementById("ruleAlerts").textContent =
        data.rule;

}


/* =========================================================
   CHART
========================================================= */

function updateChart(data) {

    const labels = Object.keys(data.attacks);

    const values = Object.values(data.attacks);

    const ctx =
        document.getElementById("attackChart").getContext("2d");


    if(attackChart) {

        attackChart.destroy();

    }


    attackChart = new Chart(ctx, {

        type: "doughnut",

        data: {

            labels: labels.length ? labels : ["No alerts"],

            datasets: [{

                data: values.length ? values : [1],

                borderWidth: 0

            }]

        },

        options: {

            responsive: true,

            maintainAspectRatio: false,

            plugins: {

                legend: {

                    position: "right",

                    labels: {

                        color: "#aeb9c9",

                        padding: 15,

                        font: {
                            size: 11
                        }

                    }

                }

            }

        }

    });

}


/* =========================================================
   TABLE
========================================================= */

function updateTable(data) {

    const table =
        document.getElementById("alertsTable");


    if(!data.alerts.length) {

        table.innerHTML = `
            <tr>
                <td colspan="7" class="empty">
                    No security alerts recorded yet.
                </td>
            </tr>
        `;

        return;

    }


    table.innerHTML = "";


    data.alerts.forEach(alert => {

        const method =
            alert.detection_method || "UNKNOWN";


        const attack =
            alert.attack_type || "Unknown";


        const source =
            alert.source_ip || "—";


        const confidence =
            alert.confidence !== null &&
            alert.confidence !== undefined
            ? Number(alert.confidence * 100).toFixed(1) + "%"
            : "—";


        const packets =
            alert.packets || "—";


        const severity =
            alert.severity || "—";


        let methodClass =
            method === "ML"
            ? "badge-ml"
            : "badge-rule";


        let severityClass =
            severity === "HIGH"
            ? "badge-high"
            : severity === "MEDIUM"
            ? "badge-medium"
            : "badge-low";


        const row = document.createElement("tr");


        row.innerHTML = `

            <td>
                ${alert.timestamp || "—"}
            </td>

            <td>
                ${source}
            </td>

            <td>
                <strong>${attack}</strong>
            </td>

            <td>
                <span class="badge ${methodClass}">
                    ${method}
                </span>
            </td>

            <td>
                ${confidence}
            </td>

            <td>
                ${packets}
            </td>

            <td>
                <span class="${severityClass}">
                    ${severity}
                </span>
            </td>

        `;


        table.appendChild(row);

    });

}


/* =========================================================
   INITIAL LOAD
========================================================= */

loadDashboard();


/* =========================================================
   AUTO REFRESH
========================================================= */

setInterval(loadDashboard, 2000);

</script>

</body>

</html>
"""


# ============================================================
# READ JSON ALERTS
# ============================================================

def read_alerts():

    alerts = []

    if not os.path.exists(JSON_LOG_FILE):

        return alerts

    try:

        with open(
            JSON_LOG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                try:

                    alert = json.loads(line)

                    alerts.append(alert)

                except json.JSONDecodeError:

                    continue

    except Exception:

        return alerts

    return alerts


# ============================================================
# MAIN DASHBOARD
# ============================================================

@app.route("/")
def home():

    return render_template_string(HTML)


# ============================================================
# API
# ============================================================

@app.route("/api/alerts")
def api_alerts():

    alerts = read_alerts()

    total = len(alerts)

    ml = sum(
        1
        for a in alerts
        if a.get("detection_method") == "ML"
    )

    rule = sum(
        1
        for a in alerts
        if a.get("detection_method") == "RULE"
    )


    attacks = Counter()


    for alert in alerts:

        attack = alert.get(
            "attack_type",
            "Unknown"
        )

        attacks[attack] += 1


    # Newest alerts first

    recent = list(
        reversed(alerts[-50:])
    )


    return jsonify({

        "total": total,

        "ml": ml,

        "rule": rule,

        "attacks": dict(attacks),

        "alerts": recent

    })


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NETWORK INTRUSION DETECTION SYSTEM")
    print("SECURITY DASHBOARD")
    print("=" * 65)

    print()
    print("Dashboard:")
    print("http://127.0.0.1:5000")
    print()

    print("Alert source:")
    print(JSON_LOG_FILE)

    print()
    print("Auto refresh: 2 seconds")
    print("=" * 65)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )