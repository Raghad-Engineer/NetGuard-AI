# NetGuard-AI: Unsupervised Network Intrusion & Anomaly Detector

## Overview
**NetGuard-AI** is a machine learning security pipeline tailored for Computer Engineering and Networking portfolios. It inspects network flow telemetry (packet rate, payload size, port diversity, TCP SYN flag ratios, and flow duration) to detect anomalous intrusions-such as **DDoS floods** and **Port Scans**-without requiring pre-labeled attack signatures during training.

## How It Works
1. **Synthetic Telemetry Generation:** Generates realistic network flow distributions comparing normal user traffic against high-rate DDoS bursts and multi-port reconnaissance scans.
2. **Feature Engineering:** Computes domain-specific network ratios including throughput (`bytes_per_sec`) and port scanning velocity (`port_diversity_rate`).
3. **Unsupervised Modeling:** Trains and compares two anomaly detection algorithms:
   - **Isolation Forest** (`scikit-learn`)
   - **One-Class SVM** with an RBF kernel (`scikit-learn`)
4. **Evaluation & Visualization:** Prints precision, recall, F1-score, and confusion matrices, and exports a diagnostic plot (`netguard_results.png`).

## Dataset Transparency Note
> **Important:** This project uses **100% synthetic (artificially generated) network telemetry data** created via statistical distributions in `main.py`. The models are not trained on live enterprise packet captures.

## Libraries & Algorithms
- **Algorithms:** Isolation Forest, One-Class Support Vector Machine (RBF Kernel)
- **Libraries:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`

## Setup & Running on Windows (VS Code)
1. Open the `NetGuard-AI` folder in **Visual Studio Code**.
2. Open the integrated terminal (`Ctrl + ~`) and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the project:
   ```bash
   python main.py
   ```

## Future Improvements
- Integrate live packet sniffing via `Scapy` or `PyShark` to score real-time local network traffic.
- Export the trained `IsolationForest` model using `joblib` for lightweight edge deployment.
