# Federated GAT + XAI cho Phát hiện Tấn công trong Mạng IoT Đa Miền

Hệ thống trình diễn Đồ án tốt nghiệp: **"Khung Học liên kết có khả năng giải thích dựa trên mạng nơ-ron đồ thị chú ý (Federated GAT + XAI) cho phát hiện tấn công trong mạng IoT đa miền"**, triển khai trên **Docker Desktop + Kubernetes (Windows 16GB RAM)** và hỗ trợ tấn công thực tế từ máy ảo **Kali Linux**.

## Cấu trúc dự án

```text
TNVer33/
├── data/                         # 8 tệp trọng số nền, đồ thị PyG, Scaler & Benchmark Cloud GPU từ Colab
├── shared/
│   └── model.py                  # Kiến trúc BotnetGAT (GATv2Conv) + GNNExplainer & Attention Rollout dùng chung
├── server/
│   ├── server_app.py             # FastAPI (port 8000): FL Coordinator (Weighted FedAvg 75%/25%) + Cloud XAI SOC
│   ├── templates/dashboard.html  # Giao diện SOC Dark Mode (Sơ đồ 3 Pod + Vis.js + Chart.js)
│   └── Dockerfile
├── client/
│   ├── client_app.py             # FastAPI (port 8080) + Sniffer (port 9999): Hybrid Graph, GAT, iptables, Local Train, XAI
│   ├── templates/client_ui.html  # Giao diện Edge Gateway (Pod Telemetry, Loss/Acc Charts, JSON Ẩn danh)
│   └── Dockerfile                # Dùng chung 1 image cho Client 1 (Smart Home) & Client 2 (Smart Factory)
├── k8s/
│   ├── server-deployment.yaml    # Deployment fl-server + Service fl-server-svc (port 8000)
│   └── clients-deployment.yaml   # 2 Pod Client (giới hạn 500m CPU / 1Gi RAM + NET_ADMIN/NET_RAW + NodePort 30001/30002)
└── deploy.ps1                    # Script PowerShell tự động build Docker, apply K8s, port-forward & hướng dẫn demo
```

## Hướng dẫn khởi chạy nhanh

1. Bật **Docker Desktop** và kích hoạt **Kubernetes** (`docker-desktop`).
2. Mở **PowerShell** tại thư mục gốc dự án và chạy:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\deploy.ps1
   ```
3. Truy cập 3 giao diện điều khiển:
   - **Cloud SOC & FL Coordinator**: `http://localhost:8000` *(NodePort dự phòng: `http://localhost:30000`)*
   - **Edge Client 1 (Smart Home)**: `http://localhost:8001` *(NodePort tấn công từ Kali: `:30001`)*
   - **Edge Client 2 (Smart Factory)**: `http://localhost:8002` *(NodePort tấn công từ Kali: `:30002`)*

Chi tiết thiết kế kiến trúc xem thêm tại [implementation_plan.md](implementation_plan.md).
