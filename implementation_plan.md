# Kế hoạch triển khai (Implementation Plan): Hệ thống Demo Federated GAT + XAI cho Mạng IoT Đa Miền

## Mục tiêu & Bối cảnh (Goal Description)

Xây dựng hoàn chỉnh hệ thống trình diễn đồ án tốt nghiệp **"Khung Học liên kết có khả năng giải thích dựa trên mạng nơ-ron đồ thị chú ý (Federated GAT + XAI) cho phát hiện tấn công trong mạng IoT đa miền"** vận hành trên **Docker Desktop + Kubernetes (Windows 16GB RAM)** và nhận lưu lượng tấn công thật từ máy ảo **Kali Linux**.

Bản kế hoạch này đã tích hợp đầy đủ hai nâng cấp trực quan phục vụ bảo vệ trước hội đồng:
1. **Giao diện Khởi tạo Hệ thống chuẩn Học liên kết (Interactive Provisioning) khi vừa bật 3 Pod**: 2 Pod Client khởi động ở trạng thái chờ (`STANDBY`). Người trình diễn chủ động bấm phát tán `global_model_v1.pth` từ Cloud Server xuống 2 Client qua mạng Kubernetes, và bấm nạp dữ liệu đồ thị cục bộ (`client_1_graphs.pt` / `client_2_graphs.pt`) ngay tại từng Pod biên (kèm biểu đồ phân bố dữ liệu & nút **1-Click Khởi tạo Nhanh Toàn bộ**).
2. **Định vị nơi Huấn luyện (Training Execution Telemetry) & Hệ thống Biểu đồ Trực quan (Chart.js)**: Chứng minh rõ ràng quá trình Fine-tune diễn ra **100% bên trong container của Pod Edge Client** (hiển thị `Pod Hostname`, `Pod IP`, giới hạn cgroup `CPU 500m / RAM 1Gi`, `0 Byte` dữ liệu thô gửi lên Cloud) trên cả giao diện Client lẫn sơ đồ 3 Pod trên Server, đi kèm biểu đồ hội tụ `Loss / Accuracy` nhảy từng Epoch và biểu đồ so sánh độ chính xác 4 lớp Trước vs. Sau khi học.

---

## Điểm cần lưu ý khi duyệt (User Review Required)

> [!IMPORTANT]
> **1. Giải đáp cơ chế "Train ở đâu?" trên Kubernetes:**
> Khi bấm **Local Fine-tune** tại một miền (ví dụ Client 1 - Smart Home), toàn bộ vòng lặp lan truyền ngược (`loss.backward()`, `optimizer.step()`) chạy **trực tiếp trên CPU giới hạn `500m` bên trong container của Pod `client-1`**, sử dụng dữ liệu đồ thị nằm trong bộ nhớ riêng của Pod đó (`/app/data`). Pod `fl-server` (Cloud) hoàn toàn **không huấn luyện trên dữ liệu** và nhận `0 byte` dữ liệu thô; Cloud chỉ nhận tệp ma trận trọng số `.pth` (~460 KB) sau khi Pod biên đã train xong để thực hiện cộng gộp có trọng số `FedAvg (75% / 25%)`.

> [!NOTE]
> **2. Tương thích môi trường dữ liệu Colab & Bảo vệ mạng Docker Desktop:**
> - Các tệp [scaler_1.pkl](file:///d:/01_Workspace/TNVer33/scaler_1.pkl), [scaler_2.pkl](file:///d:/01_Workspace/TNVer33/scaler_2.pkl) và [le_proto.pkl](file:///d:/01_Workspace/TNVer33/le_proto.pkl) được đóng gói bằng `numpy >= 2.0` và `scikit-learn == 1.6.1` (nhãn `['arp', 'icmp', 'ipv6-icmp', 'tcp', 'udp']`), nên `Dockerfile` sẽ cài đúng phiên bản tương thích.
> - Pod Client tự động dò `iptables` / `iptables-legacy` / `iptables-nft` tương thích nhân WSL2 và thêm rule ưu tiên bảo vệ cổng quản trị Web UI (`8080`) + IP của `fl-server-svc`, đảm bảo lệnh chặn thật `iptables -A INPUT -s <ip> -j DROP` khóa chặt luồng flood trên cổng `9999` mà không làm đứt giao diện điều khiển.

---

## Luồng Khởi tạo & Huấn luyện Liên kết Trực quan

```mermaid
sequenceDiagram
    participant Admin as "Người trình diễn (Browser)"
    participant Server as "Pod fl-server (Cloud :8000)"
    participant C1 as "Pod client-1 (Smart Home :8001)"
    participant C2 as "Pod client-2 (Smart Factory :8002)"

    Note over Server,C2: Giai đoạn 0: 3 Pod vừa chạy lên (Server giữ v1, 2 Client ở trạng thái STANDBY)
    Admin->>Server: Bấm "Phát tán Global Model v1 xuống 2 Client" (hoặc Nút 1-Click Bootstrap)
    Server->>C1: Push global_model_v1.pth qua K8s Service
    Server->>C2: Push global_model_v1.pth qua K8s Service
    Admin->>C1: Bấm "Nạp Đồ thị Miền cục bộ" (/app/data/client_1_graphs.pt)
    C1-->>Admin: Hiện Biểu đồ phân bố 400 đồ thị (Normal/DoS/Recon, DDoS = 0)
    Admin->>C2: Bấm "Nạp Đồ thị Miền cục bộ" (/app/data/client_2_graphs.pt)
    C2-->>Admin: Hiện Biểu đồ phân bố 400 đồ thị (Normal/DoS/Recon, DDoS = 0)

    Note over C1,Server: Giai đoạn Fine-tune Zero-Day DDoS (Chạy 100% tại Pod client-1)
    Admin->>C1: Bấm "Gán nhãn DDoS (y=1) & Local Fine-tune (5 Epochs)"
    loop Mỗi Epoch 1..5 trên CPU 500m của Pod client-1
        C1-->>Admin: WebSocket cập nhật Pod Telemetry + Biểu đồ đường Loss & Accuracy
        C1->>Server: Heartbeat trạng thái (Pod client-1 đang train Epoch k/5 | Raw Data = 0B)
        Server-->>Admin: Sơ đồ 3 Pod trên Cloud nhấp nháy tại Node Client 1
    end
    C1-->>Admin: Vẽ Biểu đồ cột 4 lớp Trước vs Sau Fine-tune (DDoS: 0% -> >95%)
    Admin->>C1: Bấm "Upload Trọng số (.pth)" (has_new_class=True)
    C1->>Server: POST /api/upload_weights/1 (chỉ gửi state_dict)
    Admin->>Server: Bấm "Tổng hợp FedAvg (75% / 25%) & Phát tán v2"
    Server->>C1: Hot-reload global_model_v2.pth
    Server->>C2: Hot-reload global_model_v2.pth + Cập nhật Biểu đồ Global v1 vs v2
```

---

## Chi tiết các thay đổi đề xuất (Proposed Changes)

### 1. Tổ chức dữ liệu & Cấu hình Docker gốc (`TNVer33/`)

#### [NEW] `data/` (Di chuyển 8 file từ thư mục gốc vào `data/`)
Di chuyển nguyên vẹn 8 tệp huấn luyện từ Google Colab vào `d:/01_Workspace/TNVer33/data/`:
- `global_model_v1.pth`, `client_1_graphs.pt`, `scaler_1.pkl`, `client_2_graphs.pt`, `scaler_2.pkl`, `le_proto.pkl`, `ddos_attack_samples.pt`, `xai_benchmark_cloud_gpu.csv`.

#### [NEW] `.dockerignore`
Loại bỏ `*.zip`, `*.ipynb`, `__pycache__/`, `.git/`, `implementation_plan.md` để giữ Docker build context gọn nhẹ nhất cho máy 16GB RAM.

---

### 2. Mô-đun Kiến trúc GAT & XAI dùng chung (`shared/`)

#### [NEW] `shared/__init__.py` & `shared/model.py`
- Định nghĩa chính xác `CLASS_NAMES = ['Normal', 'DDoS', 'DoS', 'Reconnaissance']` và 10 đặc trưng `EDGE_FEATURE_COLS`.
- Giữ nguyên **100%** class `BotnetGAT` như yêu cầu để nạp khớp `global_model_v1.pth`:

```python
class BotnetGAT(nn.Module):
    def __init__(self, node_dim=4, edge_dim=10, hidden_dim=64, heads=4, num_classes=4):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.gat1 = GATv2Conv(hidden_dim * 2, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=0.25)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        self.gat2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, concat=False, edge_dim=edge_dim, dropout=0.25)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, num_classes)
        )
```

- Các hàm dùng chung:
  - `load_model_weights(model, path)`: Dùng `torch.load(path, map_location='cpu', weights_only=True)`.
  - `load_pyg_graphs(path)`: Dùng `torch.load(path, map_location='cpu', weights_only=False)`.
  - `evaluate_per_class(model, graphs_by_class)`: Tính độ chính xác tổng thể và độ chính xác riêng của từng lớp trong 4 lớp `['Normal', 'DDoS', 'DoS', 'Reconnaissance']` để vẽ biểu đồ cột so sánh `Trước vs. Sau Fine-tune` và `Global v1 vs. Global v2`.
  - `run_gnn_explainer(model, g, epochs=60)`, `run_attention_rollout(model, g)`, `eval_subgraph_metrics(...)` và `serialize_subgraphs(g, edge_scores)` (tách bạch đồ thị IP thật tại biên và đồ thị ẩn danh `Node_1..Node_N` gửi lên Cloud).

---

### 3. Pod Server — FL Coordinator & Cloud XAI SOC Dashboard (`server/`)

#### [NEW] `server/server_app.py` (FastAPI cổng `8000`)
- **Quản lý Khởi tạo Ban đầu (Provisioning APIs)**:
  - `POST /api/distribute_model`: Đẩy `global_model_v1.pth` từ Pod Server xuống cả 2 Pod Client (`POST {client_url}/api/init_model`), cập nhật trạng thái trên sơ đồ 3 Pod.
  - `POST /api/bootstrap_all`: Nút **1-Click Khởi tạo Nhanh Toàn Hệ thống** — vừa phát `global_model_v1.pth` từ Server, vừa kích hoạt `POST {client_url}/api/init_dataset` cho cả 2 Pod Client và đánh giá baseline `Global v1`.
  - `POST /api/reset_v1`: Đưa toàn bộ Server & 2 Client về trạng thái ban đầu hoặc về `v1` để thuận tiện demo lại nhiều lần.
- **Theo dõi Vị trí Huấn luyện & Quản lý Học liên kết (FL Coordinator APIs)**:
  - `POST /api/client_telemetry`: Nhận thông tin Pod thật (`pod_hostname`, `pod_ip`, `cpu_limit`, `mem_limit`, `model_loaded`, `dataset_loaded`, `training_state`, `current_epoch`, `total_epochs`, `last_loss`, `last_acc`) từ 2 Client để hiển thị trực tiếp lên sơ đồ 3 Pod trên Cloud Dashboard, kèm bộ đếm `raw_data_received_bytes = 0`.
  - `POST /api/upload_weights/{client_id}`: Nhận file `.pth` và cờ `has_new_class`, cập nhật UI qua WebSocket.
  - `POST /api/aggregate`: Chạy `fed_avg()` có trọng số ưu tiên (**75%** cho Client có `has_new_class=True`, **25%** cho Client còn lại), nâng phiên bản `v1 -> v2`, lưu `data/global_model_v2.pth`, chấm điểm nhanh `Global v1` vs `Global v2` trên tập mẫu kiểm chứng 4 lớp (từ `test` + `ddos_attack_samples.pt` đọc chỉ để đo benchmark trên Dashboard), đẩy biểu đồ so sánh lên UI và gọi tự động `POST /api/reload_model` tới cả 2 Client.
  - `GET /api/global_model`: Cho phép Client tải file trọng số toàn cục mới nhất.
- **Cloud XAI Alert & Benchmark APIs**:
  - `POST /api/alert`: Nhận cảnh báo kèm `anonymized_subgraph` (`Node_1`, `Node_2`...), `fidelity_plus`, `fidelity_minus`, `sparsity`, `edge_latency_ms`; cập nhật danh sách cảnh báo và biểu đồ đối chiếu Latency **Edge Pod (CPU)** vs **Cloud (GPU)** (đọc từ `data/xai_benchmark_cloud_gpu.csv`) qua WebSocket `WS /ws`.

#### [NEW] `server/templates/dashboard.html` (Dark Mode SOC chuyên nghiệp)
Gồm thanh **3-Pod Live Architecture Topology & Bootstrap Bar** ở trên cùng và **4 khối SOC cốt lõi**:
1. **3-Pod Live Topology & FL Coordinator Panel**:
   - Sơ đồ kết nối trực quan giữa **Cloud Server (`fl-server`)** và **2 Edge Pods (`client-1` Smart Home, `client-2` Smart Factory)** hiện rõ `Pod Hostname`, trạng thái nạp Model/Dataset, đèn hiệu khi Pod biên đang tự train (`0 Byte dữ liệu thô lên Cloud`).
   - Cụm nút **"1. Phát Global Model v1 xuống 2 Client"**, **"⚡ 1-Click Khởi tạo Nhanh"**, và **"Tổng hợp trọng số (FedAvg 75%/25%) & Phát tán v2"**, kèm **Biểu đồ cột (Chart.js) so sánh độ chính xác 4 lớp `Global Model v1` vs `Global Model v2`**.
2. **Real-time Alert Feed**: Danh sách cảnh báo nhảy trực tiếp qua WebSocket, lọc theo `All` / `Smart Home (Domain 1)` / `Smart Factory (Domain 2)`.
3. **Subgraph XAI Viewer (Vis.js)**: Hiển thị đồ thị giải thích tương tác khi click vào cảnh báo, tô đỏ đậm các node/cạnh trọng số cao, kèm nhãn xác thực quyền riêng tư (*IP thật đã ẩn danh tại Edge*).
4. **XAI Metrics & Edge vs. Cloud Latency (Chart.js)**: Hiện `Fidelity+`, `Fidelity-`, `Sparsity (%)` của cảnh báo đang chọn và biểu đồ cột so sánh Latency trung bình giữa **Edge Pod (CPU)** thực tế với **Cloud (GPU)** từ `data/xai_benchmark_cloud_gpu.csv`.

#### [NEW] `server/Dockerfile`
Base `python:3.10-slim`, cài CPU-only PyTorch + `torch-geometric`, `fastapi`, `uvicorn[standard]`, `scikit-learn>=1.6.1`, `numpy>=2.0`, `pandas`, `joblib`, `httpx`, `python-multipart`.

---

### 4. Hai Pod Client — Edge AI Gateway (`client/`)

#### [NEW] `client/client_app.py` (FastAPI cổng `8080` + Sniffer cổng `9999`)
Phân biệt bằng biến môi trường `CLIENT_ID` (`1`/`2`), `DOMAIN_NAME` (`Smart Home`/`Smart Factory`), `SERVER_URL` (`http://fl-server-svc:8000`), `ATTACK_PORT` (`9999`).
- **Khởi tạo Pod ở trạng thái `STANDBY` & Đọc Pod Telemetry thật**:
  - Đọc trực tiếp thông tin container từ hệ điều hành Linux của Pod: `pod_hostname = socket.gethostname()`, `pod_ip`, `cpu_limit` từ `/sys/fs/cgroup/cpu.max` (`500m`), `mem_limit` từ `/sys/fs/cgroup/memory.max` (`1Gi`), lượng RAM đang tiêu thụ từ `/proc/self/status`.
  - `POST /api/init_model`: Tải `global_model_v1.pth` từ `SERVER_URL/api/global_model` qua HTTP, nạp vào `BotnetGAT` (`weights_only=True`), báo trạng thái `model_loaded = True` (`v1`).
  - `POST /api/init_dataset`: Nạp dữ liệu cục bộ của miền tại Pod (`data/client_{CLIENT_ID}_graphs.pt` với `weights_only=False`, `scaler_{CLIENT_ID}.pkl`, `le_proto.pkl`, `ddos_attack_samples.pt`), thống kê số lượng đồ thị theo từng lớp (`Normal`, `DoS`, `Reconnaissance`, `DDoS=0`) để vẽ biểu đồ phân bố dữ liệu trên UI.
- **Bộ bắt gói tin sống từ Kali Linux (Live Sniffer) + Lai ghép đồ thị IoT**:
  - Lắng nghe đồng thời TCP/UDP socket + `scapy` `AsyncSniffer` trên cổng `9999`. Khi có luồng flood từ Kali (`hping3 -S -p 30001 --flood <IP_Win>`), gom cửa sổ gói tin theo `src_ip`, tính 10 đặc trưng `EDGE_FEATURE_COLS` + 4 đặc trưng đỉnh, chuẩn hóa bằng `scaler_{CLIENT_ID}.pkl` và ghép lai với đồ thị nền `Normal` của miền.
  - Hỗ trợ đầy đủ 3 nút dự phòng (**Demo Controls**): `POST /api/simulate/normal`, `POST /api/simulate/ddos` (từ `ddos_attack_samples.pt`), `POST /api/simulate/dos`.
- **Nhận diện bất thường & Cô lập thật bằng `iptables`**:
  - `POST /api/isolate` & `POST /api/unblock`: Kiểm tra bảo vệ `127.0.0.1`, Pod IP và IP của `fl-server-svc`; chạy thật `iptables -A INPUT -s <ip> -j DROP` / `-D`, trả về kết quả trực tiếp của `iptables -L INPUT -n -v` để hiển thị số gói tin bị chặn ở tầng nhân mạng.
- **Gán nhãn, Train cục bộ trực quan (`POST /api/local_train`) & Đồng bộ FL**:
  - Đánh giá độ chính xác 4 lớp **trước khi train** (`before_metrics`).
  - Gán nhãn `DDoS (y=1)` cho đồ thị tấn công vừa bắt được, nhân bản cân bằng và trộn cùng tập mẫu replay của miền (`Normal`, `DoS`, `Reconnaissance`) ngay trong RAM của Pod biên.
  - Chạy fine-tune **5 epoch** trên CPU của Pod biên (~5–10 giây). Sau từng epoch:
    - Stream qua WebSocket về Client UI: `epoch`, `loss`, `train_acc`, `ddos_acc`, `elapsed_ms`, `pod_hostname`, `rss_memory_mb`.
    - Gửi heartbeat nhẹ lên Server (`POST /api/client_telemetry`) để sơ đồ trên Cloud Dashboard sáng đèn tại đúng Pod biên đang train.
  - Đánh giá độ chính xác 4 lớp **sau khi train** (`after_metrics`) và gửi dữ liệu vẽ **Biểu đồ cột Trước vs. Sau Fine-tune**.
  - `POST /api/send_weights`: Upload `state_dict` lên `SERVER_URL/api/upload_weights/{CLIENT_ID}` (`has_new_class=True`).
  - `POST /api/reload_model`: Tải và nạp nóng `global_model_v2.pth`, đồng thời tự động chấm lại độ chính xác 4 lớp (để ngay cả Client 2 chưa từng train DDoS cũng hiện biểu đồ độ chính xác lớp `DDoS` nhảy từ `0%` lên `>95%` ngay sau khi nhận `v2`!).
- **Local XAI Engine (`POST /api/explain`)**:
  - Tuỳ chọn `GNNExplainer` (`epochs=60`) hoặc `Attention Rollout`, đo `Latency (ms)` thực tế trên Edge CPU, tính `Fidelity+`, `Fidelity-`, `Sparsity (%)`, ẩn danh IP thành `Node_1`, `Node_2`..., hiển thị bản xem trước gói JSON ẩn danh ngay trên Client UI và gửi lên `SERVER_URL/api/alert`.

#### [NEW] `client/templates/client_ui.html`
Giao diện quản trị Edge Domain hiện đại (Bootstrap 5 + Vis.js + Chart.js) gồm 5 khu vực trực quan:
1. **Bước Khởi tạo Biên (Edge Provisioning Banner & Dataset Chart)**: Hiển thị trạng thái nhận `Global Model` từ Server + Nút **"Nạp Dữ liệu Đồ thị Cục bộ (`client_{id}_graphs.pt`)"** kèm **Biểu đồ phân bố lớp dữ liệu của Miền (Chart.js)**.
2. **Giám sát Lưu lượng Sống (Live Sniffer Port 9999) & Demo Controls**: Bộ đếm gói tin từ Kali, 3 nút bơm lưu lượng dự phòng (`Normal`, `DDoS`, `DoS`), kết quả dự đoán và cảnh báo Zero-Day.
3. **Cô lập Tầng mạng Thực tế (`iptables` Firewall Panel)**: Danh sách IP nghi vấn, nút **Cô lập IP (`iptables DROP`)** / **Gỡ chặn (`Unblock`)**, và màn hình terminal `iptables -L INPUT -n -v`.
4. **Trung tâm Huấn luyện Cục bộ & Định vị Thực thi (Local Fine-tuning & Pod Telemetry)**:
   - Hộp thông số phần cứng thực tế khẳng định **"Train ở đâu"**: `Pod Hostname`, `Pod IP`, `Device: Edge CPU (Limit 500m / RAM 1Gi)`, `Data Privacy: 100% Local (/app/data - 0B sent to Cloud)`.
   - **Biểu đồ đường (Chart.js)**: Đường `Loss` và `Accuracy (%)` nhảy trực tiếp qua từng Epoch `1..5`.
   - **Biểu đồ cột (Chart.js)**: So sánh độ chính xác 4 lớp `['Normal', 'DDoS', 'DoS', 'Reconnaissance']` **Trước vs. Sau Fine-tune / Hot-reload v2**.
   - Nút **Upload Trọng số lên Cloud** & trạng thái đồng bộ `v1 -> v2`.
5. **Giải thích Mô hình tại Biên (Local XAI & Privacy Preview)**: Chọn `GNNExplainer` / `Attention Rollout`, đồ thị `Vis.js` (hiện IP thật cho quản trị viên cục bộ), thẻ `Fidelity+ / Fidelity- / Sparsity / Edge Latency` và khung **JSON Preview đã ẩn danh (`Node_1`, `Node_2`...)** gửi lên Cloud.

#### [NEW] `client/Dockerfile`
Dùng chung tầng base Python + CPU PyTorch với Server (tối ưu cache RAM/ổ cứng), cài thêm `iptables`, `libpcap0.8`, `iproute2`, `scapy`.

---

### 5. Triển khai Kubernetes & Script Tự động (`k8s/` & `deploy.ps1`)

#### [NEW] `k8s/server-deployment.yaml`
Deployment `fl-server` (`imagePullPolicy: Never`) + Service `fl-server-svc` (port `8000`).

#### [NEW] `k8s/clients-deployment.yaml`
2 Deployment `client-1` (`Smart Home`) và `client-2` (`Smart Factory`) với `imagePullPolicy: Never`, giới hạn tài nguyên chuẩn thiết bị biên `limits: { cpu: "500m", memory: "1Gi" }`, `securityContext: { runAsUser: 0, capabilities: { add: ["NET_ADMIN", "NET_RAW"] } }`, và 2 Service `NodePort` mở cổng tấn công TCP/UDP `30001` (Client 1) & `30002` (Client 2).

#### [NEW] `deploy.ps1`
Script PowerShell tự động build 2 Docker image, `kubectl apply -f k8s/`, chờ 3 Pod `Running`, bật `port-forward` cho `localhost:8000` (Cloud SOC), `localhost:8001` (Client 1), `localhost:8002` (Client 2) và in hướng dẫn trình diễn chi tiết từng bước (từ bước Khởi tạo Model/Đồ thị trên UI -> Bắn `hping3` từ Kali -> Cô lập `iptables` -> Local Fine-tune xem biểu đồ & vị trí Pod -> Tổng hợp `FedAvg` -> Kiểm chứng `v2` trên Client 2).

---

## Kế hoạch Kiểm chứng (Verification Plan)

### Kiểm tra Tự động (Automated Verification)
1. Kiểm tra di chuyển đủ 8 tệp dữ liệu vào `data/` và xác thực cú pháp toàn bộ tệp Python, HTML/JS, Kubernetes YAML:
   ```powershell
   kubectl apply --dry-run=client -f k8s/
   ```
2. Build thử nghiệm Docker image và chạy script kiểm thử nhanh bên trong container để xác minh:
   - Nạp thành công `global_model_v1.pth` (`weights_only=True`), `client_1_graphs.pt`, `client_2_graphs.pt`, `ddos_attack_samples.pt` (`weights_only=False`), `scaler_1.pkl`, `scaler_2.pkl`, `le_proto.pkl`.
   - Kiểm tra API khởi tạo (`init_model`, `init_dataset`), vòng lặp `local_train` 5 epoch, thuật toán `fed_avg` (75%/25%) và cả 2 thuật toán XAI (`GNNExplainer` & `Attention Rollout`) chạy không phát sinh bất kỳ lỗi nào.

### Kiểm tra Thủ công trên Trình duyệt & Kali Linux (Manual Verification)
1. Chạy `.\deploy.ps1` trên PowerShell Windows và mở 3 tab trình duyệt: `http://localhost:8000` (Cloud Dashboard), `http://localhost:8001` (Smart Home), `http://localhost:8002` (Smart Factory).
2. Bấm phát tán `Global Model v1` từ Cloud và bấm nạp Đồ thị miền cục bộ trên 2 Client -> Quan sát trạng thái chuyển sang `Ready` và biểu đồ phân bố dữ liệu xuất hiện.
3. Chạy lệnh flood từ Kali Linux `sudo hping3 -S -p 30001 --flood <IP_Windows>` (hoặc nút bơm DDoS dự phòng) -> Kiểm tra cảnh báo bất thường, bấm **Cô lập IP (`iptables DROP`)** xem bảng rule cập nhật, bấm **Local Fine-tune** quan sát thông tin Pod đang train + biểu đồ đường Loss/Acc + biểu đồ cột Trước/Sau, sau đó đồng bộ `FedAvg` lên `v2` và kiểm chứng ngay trên Client 2 (`:30002`).
