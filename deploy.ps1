param(
    [switch]$PortsOnly
)

# ==============================================================================
# SCRIPT TRIEN KHAI TU DONG HE THONG DEMO DO AN TOT NGHIEP
# De tai: Khung Hoc lien ket co kha nang giai thich dua tren mang no-ron do thi
#         chu y (Federated GAT + XAI) cho phat hien tan cong mang IoT da mien
# Moi truong: Windows Docker Desktop + Kubernetes (16GB RAM) + Kali Linux Attack
# ==============================================================================

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  FEDERATED GAT + XAI MULTI-DOMAIN IOT DEMO DEPLOYMENT (KUBERNETES)" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

if (-not $PortsOnly) {
    # 1. Kiem tra du lieu trong thu muc data/
    $RequiredFiles = @(
        "data/global_model_v1.pth",
        "data/client_1_graphs.pt",
        "data/scaler_1.pkl",
        "data/client_2_graphs.pt",
        "data/scaler_2.pkl",
        "data/le_proto.pkl",
        "data/ddos_attack_samples.pt",
        "data/xai_benchmark_cloud_gpu.csv"
    )
    foreach ($f in $RequiredFiles) {
        if (-not (Test-Path $f)) {
            Write-Error "Thieu file du lieu bat buoc: $f. Hay kiem tra lai thu muc data/!"
            exit 1
        }
    }
    Write-Host "[1/5] Da xac minh day du 8 file du lieu tien huan luyen trong data/." -ForegroundColor Green

    # 2. Chuyen sang context docker-desktop (neu co)
    try {
        $contexts = kubectl config get-contexts -o name 2>$null
        if ($contexts -contains "docker-desktop") {
            kubectl config use-context docker-desktop | Out-Null
            Write-Host "[2/5] Dang su dung Kubernetes context: docker-desktop" -ForegroundColor Green
        }
    } catch {
        Write-Warning "Khong the tu dong chuyen context docker-desktop. Vui long bat Kubernetes trong Docker Desktop!"
    }

    # 3. Build 2 Docker Images
    Write-Host "`n[3/5] Dang build Docker Image cho Cloud Server (federated-gat-server:v3)..." -ForegroundColor Yellow
    docker build -t federated-gat-server:v3 -f server/Dockerfile .
    if ($LASTEXITCODE -ne 0) { throw "Build federated-gat-server that bai!" }

    Write-Host "`n[3/5] Dang build Docker Image dung chung cho 2 Edge Clients (federated-gat-client:v4)..." -ForegroundColor Yellow
    docker build -t federated-gat-client:v4 -f client/Dockerfile .
    if ($LASTEXITCODE -ne 0) { throw "Build federated-gat-client that bai!" }
    Write-Host "-> Build thanh cong ca 2 Docker Images!" -ForegroundColor Green

    # 4. Trien khai len Kubernetes & cho 3 Pod san sang
    Write-Host "`n[4/5] Dang trien khai cac Pod len Kubernetes (kubectl apply -f k8s/)..." -ForegroundColor Yellow
    kubectl apply -f k8s/server-deployment.yaml
    kubectl apply -f k8s/clients-deployment.yaml

    kubectl rollout restart deployment/fl-server deployment/client-1 deployment/client-2 | Out-Null

    Write-Host "-> Dang doi 3 Pod (fl-server, client-1, client-2) chuyen sang trang thai Ready..." -ForegroundColor Cyan
    kubectl rollout status deployment/fl-server --timeout=180s
    kubectl rollout status deployment/client-1 --timeout=180s
    kubectl rollout status deployment/client-2 --timeout=180s

    Write-Host "`nDanh sach cac Pod & Service dang chay:" -ForegroundColor Green
    kubectl get pods -o wide
    kubectl get svc
}

# 5. Mo Port-Forward nen cho localhost:8000, 8001, 8002 va cong tan cong 30001, 30002
Write-Host "`n[5/5] Dang thiet lap Port-Forward ra trinh duyet & cong Kali (8000, 8001, 8002, 30001, 30002)..." -ForegroundColor Yellow
try {
    Get-CimInstance Win32_Process -Filter "Name='kubectl.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -match "port-forward"
    } | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
} catch {}

Start-Process -WindowStyle Hidden -FilePath "kubectl" -ArgumentList "port-forward svc/fl-server-svc 8000:8000"
Start-Process -WindowStyle Hidden -FilePath "kubectl" -ArgumentList "port-forward svc/client-1-svc 8001:8080"
Start-Process -WindowStyle Hidden -FilePath "kubectl" -ArgumentList "port-forward svc/client-2-svc 8002:8080"
Start-Process -WindowStyle Hidden -FilePath "kubectl" -ArgumentList "port-forward --address 0.0.0.0 svc/client-1-svc 30001:9999"
Start-Process -WindowStyle Hidden -FilePath "kubectl" -ArgumentList "port-forward --address 0.0.0.0 svc/client-2-svc 30002:9999"
Start-Sleep -Seconds 2

# Tu dong lay dia chi IPv4 cua may Windows de chay lenh tu Kali Linux
$WinIPs = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.InterfaceAlias -notlike "*Loopback*"
} | Select-Object -ExpandProperty IPAddress
$PrimaryIP = if ($WinIPs) { ($WinIPs | Select-Object -First 1) } else { "<IP_Windows>" }

Write-Host "`n========================================================================" -ForegroundColor Green
Write-Host "  HE THONG DA KHOI CHAY THANH CONG! DIA CHI TRUY CAP GIAO DIEN WEB:" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  1. Cloud SOC & FL Coordinator : http://localhost:8000" -ForegroundColor Cyan
Write-Host "  2. Edge Client 1 (Smart Home) : http://localhost:8001  (Cong Kali: 30001)" -ForegroundColor Cyan
Write-Host "  3. Edge Client 2 (Smart Fact.): http://localhost:8002  (Cong Kali: 30002)" -ForegroundColor Cyan
Write-Host "  * IP may Windows phat hien    : $($WinIPs -join ', ')" -ForegroundColor Yellow

Write-Host "`n========================================================================" -ForegroundColor Magenta
Write-Host "  KICH BAN TRINH DIEN DO AN 6 BUOC (KEM LENH TAN CONG KALI LINUX)" -ForegroundColor Magenta
Write-Host "========================================================================" -ForegroundColor Magenta
Write-Host @"
[BUOC 1] KHOI TAO MODEL & DO THI CUC BO TREN GIAO DIEN (PROVISIONING):
  - Mo ca 3 tab trinh duyet (:8000, :8001, :8002) -> Quan sat 2 Pod Client o trang thai STANDBY.
  - Tren Cloud SOC (:8000): Bam '1. Phat Global Model xuong 2 Client' (hoac '1-Click Khoi tao Nhanh').
  - Tren Client 1 (:8001) & Client 2 (:8002): Bam 'Nap Do thi & Bo chuan hoa Mien' -> Xem bieu do (Lop DDoS = 0).

[BUOC 2] TAN CONG ZERO-DAY DDoS TU MAY AO KALI LINUX VAO MIEN 1 (SMART HOME):
  - Tu may ao Kali Linux, ban goi tin Flood vao cong 30001 cua Client 1:
      sudo hping3 -S -p 30001 --flood $PrimaryIP
    (Hoac bam nut 'Gia lap tan cong DDoS' tren http://localhost:8001)
  - Quan sat Client 1 (:8001): Model v1 chua hoc DDoS nen doan nham sang 'DoS' -> Bat canh bao ZERO-DAY!

[BUOC 3] CO LAP THAT O TANG MANG BANG IPTABLES TAI POD CLIENT 1:
  - Tren Client 1 (:8001), muc 3 (iptables): Bam 'Co lap IP (DROP)' canh IP nguon nghi van.
  - Quan sat khung terminal 'iptables -L INPUT -n -v' hien thi rule DROP that trong nhan Linux.

[BUOC 4] GAN NHAN & FINE-TUNE CUC BO TAI EDGE POD 1 + XEM BIEU DO TRUC QUAN:
  - Tren Client 1 (:8001), muc 4: Chi ro hop thong tin Pod dang train (Pod Hostname, CPU 500m, 0 Byte du lieu tho len Cloud).
  - Bam '1. Gan nhan DDoS (y=1) & Train Cuc bo (5 Epochs)' -> Xem duong Loss/Acc nhay tung Epoch & bieu do 4 lop.
  - Bam '2. Upload Trong so (.pth)' de gui state_dict kem co uu tien tri thuc moi len Cloud Server.

[BUOC 5] TONG HOP TRONG SO UU TIEN (WEIGHTED FEDAVG 75%/25%) & HOT-RELOAD v2:
  - Chuyen sang Cloud SOC (:8000), bam 'Tong hop trong so (FedAvg Uu tien 75%/25%) & Phat tan Hot-Reload'.
  - Server nang cap len Global Model v2 va tu dong day v2 xuong ca Client 1 & Client 2!

[BUOC 6] KIEM CHUNG TRI THUC LIEN KET TREN CLIENT 2 (SMART FACTORY) & GIAI THICH XAI:
  - Mo Client 2 (:8002), ban tan cong vao cong 30002 hoac bam 'Gia lap tan cong DDoS':
      sudo hping3 -S -p 30002 --flood $PrimaryIP
  - Nho Global Model v2, Client 2 nhan dien CHINH XAC ngay lop 'DDoS' (100% / 5/5 mau kiem thu)!
  - Tai muc 5 (Local XAI), chay ca 'Attention Rollout' (~2ms) & 'GNNExplainer' (~300ms) roi xem do thi an danh tren Cloud SOC (:8000).
"@ -ForegroundColor White
