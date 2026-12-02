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

## Điểm nổi bật của kịch bản vận hành chuẩn SOC (Open-Set + Class-Incremental FL)

1. **Phát hiện Bất thường Mở khách quan (Open-Set OOD & Graph Topology Forensics)**: Không dùng nhãn đáp án cứng; kết hợp hình thái đồ thị (`Fan-in`, `srate_z`, `drate_z`, `state_z`) với độ bất định `Softmax Entropy` & `Margin` để phát hiện cả `Zero-Day DDoS` lẫn các kiểu tấn công hoàn toàn mới từ Kali Linux.
2. **Quy trình Chuyên gia SOC có XAI dẫn đường (Human-in-the-Loop)**: Cô lập IP tức thời bằng `iptables` $\rightarrow$ Chạy `Attention Rollout` / `GNNExplainer` xem Subgraph nội bộ $\rightarrow$ Chuyên gia chọn nhãn đã có (`y = 0..3`) **hoặc tự đặt tên Lớp tấn công mới thứ 5, thứ 6 (`y = 4, 5...`)**.
3. **Mở rộng Động Tầng Phân loại & Hợp nhất Liên kết Đứt gãy Kích thước (`Dynamic Head Expansion + Heterogeneous FedAvg`)**: Tự động mở rộng `BotnetGAT.classifier[4]` từ `Linear(64, K)` lên `Linear(64, K+1)` ngay tại Pod biên (vẫn tương thích 100% `global_model_v1.pth` lúc khởi động), đóng băng gradient các khe vắng mặt chống quên kiến thức, và đồng bộ lớp mới sang toàn bộ các miền IoT khác qua `FedAvg` mà không gửi bất kỳ byte dữ liệu thô nào lên Cloud!

Chi tiết thiết kế kiến trúc xem thêm tại [implementation_plan.md](implementation_plan.md).
