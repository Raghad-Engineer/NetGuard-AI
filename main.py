import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def generate_synthetic_network_traffic(n_normal=1500, n_ddos=120, n_portscan=100, seed=42):
    rng = np.random.default_rng(seed)

    normal = pd.DataFrame({
        "packet_rate": rng.normal(loc=45.0, scale=12.0, size=n_normal).clip(5, 120),
        "avg_packet_size": rng.normal(loc=680.0, scale=180.0, size=n_normal).clip(64, 1500),
        "unique_dst_ports": rng.poisson(lam=2.5, size=n_normal).clip(1, 15),
        "syn_flag_ratio": rng.beta(a=2.0, b=10.0, size=n_normal),
        "flow_duration_ms": rng.exponential(scale=450.0, size=n_normal).clip(10, 5000),
        "label": 0,
        "attack_type": "Normal"
    })

    ddos = pd.DataFrame({
        "packet_rate": rng.normal(loc=420.0, scale=75.0, size=n_ddos).clip(200, 800),
        "avg_packet_size": rng.normal(loc=110.0, scale=35.0, size=n_ddos).clip(40, 300),
        "unique_dst_ports": rng.poisson(lam=1.2, size=n_ddos).clip(1, 5),
        "syn_flag_ratio": rng.beta(a=12.0, b=2.0, size=n_ddos),
        "flow_duration_ms": rng.exponential(scale=60.0, size=n_ddos).clip(1, 400),
        "label": 1,
        "attack_type": "DDoS_Flood"
    })

    portscan = pd.DataFrame({
        "packet_rate": rng.normal(loc=140.0, scale=30.0, size=n_portscan).clip(60, 260),
        "avg_packet_size": rng.normal(loc=74.0, scale=15.0, size=n_portscan).clip(40, 150),
        "unique_dst_ports": rng.poisson(lam=48.0, size=n_portscan).clip(20, 120),
        "syn_flag_ratio": rng.beta(a=9.0, b=3.0, size=n_portscan),
        "flow_duration_ms": rng.exponential(scale=90.0, size=n_portscan).clip(5, 600),
        "label": 1,
        "attack_type": "Port_Scan"
    })

    df = pd.concat([normal, ddos, portscan], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def engineer_features(df):
    features = df[["packet_rate", "avg_packet_size", "unique_dst_ports", "syn_flag_ratio", "flow_duration_ms"]].copy()
    features["bytes_per_sec"] = features["packet_rate"] * features["avg_packet_size"]
    features["port_diversity_rate"] = features["unique_dst_ports"] / (features["flow_duration_ms"] + 1.0)
    return features


def plot_results(df, iso_preds, ocsvm_preds, output_path="netguard_results.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    normal_mask = df["label"] == 0
    anomaly_mask = df["label"] == 1

    axes[0].scatter(
        df.loc[normal_mask, "packet_rate"],
        df.loc[normal_mask, "unique_dst_ports"],
        c="#2b7bba", alpha=0.5, label="Normal Traffic", s=18
    )
    axes[0].scatter(
        df.loc[anomaly_mask, "packet_rate"],
        df.loc[anomaly_mask, "unique_dst_ports"],
        c="#d9534f", alpha=0.75, label="True Anomalies (DDoS / Scan)", s=24
    )
    axes[0].set_title("Synthetic Network Telemetry Distribution")
    axes[0].set_xlabel("Packet Rate (packets/s)")
    axes[0].set_ylabel("Unique Destination Ports")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    iso_f1 = f1_score(df["label"], iso_preds)
    ocsvm_f1 = f1_score(df["label"], ocsvm_preds)
    models = ["Isolation Forest", "One-Class SVM"]
    scores = [iso_f1, ocsvm_f1]

    bars = axes[1].bar(models, scores, color=["#1b9e77", "#7570b3"], width=0.45)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Unsupervised Anomaly Detection F1-Score")
    axes[1].set_ylabel("F1-Score")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    for bar, score in zip(bars, scores):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, score + 0.03, f"{score:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    print("=== NetGuard-AI: Unsupervised Network Intrusion & Anomaly Detector ===")
    print("[1/4] Generating synthetic network flow dataset...")
    df = generate_synthetic_network_traffic()
    os.makedirs("data", exist_ok=True)
    csv_path = os.path.join("data", "synthetic_network_flows.csv")
    df.to_csv(csv_path, index=False)
    print(f"      Saved {len(df)} synthetic flow records to {csv_path}")

    print("[2/4] Engineering network telemetry features & scaling...")
    X = engineer_features(df)
    y_true = df["label"].values
    contamination_rate = float(y_true.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("[3/4] Training unsupervised anomaly detectors...")
    iso_forest = IsolationForest(n_estimators=150, contamination=contamination_rate, random_state=42)
    iso_raw = iso_forest.fit_predict(X_scaled)
    iso_preds = np.where(iso_raw == -1, 1, 0)

    oc_svm = OneClassSVM(kernel="rbf", gamma="scale", nu=contamination_rate)
    ocsvm_raw = oc_svm.fit_predict(X_scaled)
    ocsvm_preds = np.where(ocsvm_raw == -1, 1, 0)

    print("\n--- Isolation Forest Evaluation ---")
    print(classification_report(y_true, iso_preds, target_names=["Normal", "Anomaly"]))
    print("Confusion Matrix:\n", confusion_matrix(y_true, iso_preds))

    print("\n--- One-Class SVM Evaluation ---")
    print(classification_report(y_true, ocsvm_preds, target_names=["Normal", "Anomaly"]))
    print("Confusion Matrix:\n", confusion_matrix(y_true, ocsvm_preds))

    print("[4/4] Saving diagnostic plot to netguard_results.png...")
    plot_results(df, iso_preds, ocsvm_preds, "netguard_results.png")
    print("Done! Pipeline executed successfully.")


if __name__ == "__main__":
    main()
