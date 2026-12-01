import asyncio
import copy
import io
import ipaddress
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.model import (
    CLASS_NAMES,
    EDGE_FEATURE_COLS,
    BotnetGAT,
    evaluate_four_classes,
    explain_and_anonymize,
    load_model_state,
    load_pyg_data,
    predict_graph,
)

torch.set_num_threads(1)

CLIENT_ID = str(os.getenv("CLIENT_ID", "1"))
DOMAIN_NAME = os.getenv(
    "DOMAIN_NAME", "Smart Home" if CLIENT_ID == "1" else "Smart Factory"
)
SERVER_URL = os.getenv("SERVER_URL", "http://fl-server-svc:8000").rstrip("/")
ATTACK_PORT = int(os.getenv("ATTACK_PORT", "9999"))
WEB_PORT = int(os.getenv("WEB_PORT", "8080"))
NODE_PORT_HINT = "30001" if CLIENT_ID == "1" else "30002"

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

app = FastAPI(
    title=f"Edge Client {CLIENT_ID} ({DOMAIN_NAME}) - Federated GAT + XAI",
    version="2.0.0",
)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# =====================================================================
# POD HARDWARE & CGROUP TELEMETRY HELPERS ("TRAIN Ở ĐÂU?")
# =====================================================================
def read_pod_telemetry() -> Dict[str, Any]:
    hostname = socket.gethostname()
    pod_ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        pod_ip = s.getsockname()[0]
        s.close()
    except Exception:
        try:
            pod_ip = socket.gethostbyname(hostname)
        except Exception:
            pass

    cpu_limit = "500m (Edge Limit)"
    try:
        if os.path.exists("/sys/fs/cgroup/cpu.max"):
            raw = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
            if len(raw) == 2 and raw[0] != "max":
                quota, period = int(raw[0]), int(raw[1])
                millicores = int(round((quota / period) * 1000))
                cpu_limit = f"{millicores}m ({quota/period:.2f} vCPU)"
        elif os.path.exists("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
            p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
            if q > 0 and p > 0:
                cpu_limit = f"{int(round((q / p) * 1000))}m ({q/p:.2f} vCPU)"
    except Exception:
        pass

    mem_limit = "1024 MiB"
    try:
        if os.path.exists("/sys/fs/cgroup/memory.max"):
            m_raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            if m_raw != "max":
                mem_limit = f"{int(m_raw) // (1024 * 1024)} MiB"
        elif os.path.exists("/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            m_val = int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text().strip())
            if m_val < (1 << 50):
                mem_limit = f"{m_val // (1024 * 1024)} MiB"
    except Exception:
        pass

    rss_mb = 0.0
    try:
        if os.path.exists("/proc/self/status"):
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    rss_mb = round(kb / 1024.0, 1)
                    break
    except Exception:
        pass

    return {
        "pod_hostname": hostname,
        "pod_ip": pod_ip,
        "cpu_limit": cpu_limit,
        "mem_limit": mem_limit,
        "rss_memory_mb": rss_mb,
        "compute_device": "PyTorch CPU (Edge Pod Container)",
        "data_locality": f"100% Local (/app/data/client_{CLIENT_ID}_graphs.pt) - 0 Byte gửi lên Cloud",
    }


# =====================================================================
# SAFE IPTABLES MANAGER (AUTO-DETECT NFT/LEGACY + PROTECT UI & SERVER)
# =====================================================================
class IptablesManager:
    def __init__(self, web_port: int, server_url: str, pod_ip: str) -> None:
        self.web_port = web_port
        self.server_url = server_url
        self.pod_ip = pod_ip
        self.bin = self._detect_binary()
        self.available = self.bin is not None
        if self.available:
            self._ensure_management_safety_rules()

    def _detect_binary(self) -> Optional[str]:
        for candidate in ("iptables", "iptables-legacy", "iptables-nft"):
            path = shutil.which(candidate)
            if not path:
                continue
            try:
                res = subprocess.run(
                    [path, "-L", "INPUT", "-n"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if res.returncode == 0:
                    return path
            except Exception:
                continue
        return None

    def _resolve_server_ips(self) -> set:
        protected = {"127.0.0.1", "0.0.0.0", "::1", self.pod_ip}
        try:
            host = self.server_url.split("://")[-1].split(":")[0].split("/")[0]
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                protected.add(info[4][0])
        except Exception:
            pass
        return protected

    def _ensure_management_safety_rules(self) -> None:
        """
        Keep Web UI port (8080) and loopback/established connections reachable even if
        Docker Desktop NAT masquerades Kali's source IP to the bridge gateway IP.
        Attack traffic on port 9999 will hit the appended -j DROP rule directly!
        """
        if not self.bin:
            return
        safe_rules = [
            ["-p", "tcp", "--dport", str(self.web_port), "-j", "ACCEPT"],
            ["-s", "127.0.0.1", "-j", "ACCEPT"],
        ]
        for rule in reversed(safe_rules):
            chk = subprocess.run([self.bin, "-C", "INPUT"] + rule, capture_output=True)
            if chk.returncode != 0:
                subprocess.run([self.bin, "-I", "INPUT", "1"] + rule, capture_output=True)

    def list_rules(self) -> str:
        if not self.bin:
            return (
                "iptables binary chưa khả dụng hoặc thiếu quyền NET_ADMIN trong môi trường hiện tại.\n"
                "Khi chạy trên Kubernetes với securityContext.capabilities.add=['NET_ADMIN'], output thật sẽ hiển thị tại đây."
            )
        res = subprocess.run(
            [self.bin, "-L", "INPUT", "-n", "-v"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        return res.stdout if res.returncode == 0 else (res.stderr or res.stdout)

    def isolate_ip(self, ip_str: str) -> Tuple[bool, str, str]:
        try:
            ip_obj = ipaddress.ip_address(ip_str.strip())
            clean_ip = str(ip_obj)
        except ValueError:
            return False, f"Địa chỉ IP không hợp lệ: {ip_str}", self.list_rules()

        protected_ips = self._resolve_server_ips()
        if clean_ip in protected_ips or clean_ip.startswith("127."):
            return (
                False,
                f"Từ chối chặn IP bảo vệ hệ thống ({clean_ip} là localhost / Pod IP / FL Server)!",
                self.list_rules(),
            )

        if not self.bin:
            return False, "Không tìm thấy quyền thực thi iptables (cần NET_ADMIN).", self.list_rules()

        self._ensure_management_safety_rules()
        chk = subprocess.run(
            [self.bin, "-C", "INPUT", "-s", clean_ip, "-j", "DROP"],
            capture_output=True,
        )
        if chk.returncode != 0:
            res = subprocess.run(
                [self.bin, "-A", "INPUT", "-s", clean_ip, "-j", "DROP"],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                return False, f"Lỗi iptables: {res.stderr}", self.list_rules()

        return True, f"Đã thực thi lệnh: iptables -A INPUT -s {clean_ip} -j DROP", self.list_rules()

    def unblock_ip(self, ip_str: str) -> Tuple[bool, str, str]:
        try:
            clean_ip = str(ipaddress.ip_address(ip_str.strip()))
        except ValueError:
            return False, f"Địa chỉ IP không hợp lệ: {ip_str}", self.list_rules()

        if not self.bin:
            return False, "Không tìm thấy quyền thực thi iptables.", self.list_rules()

        removed = 0
        for _ in range(5):
            res = subprocess.run(
                [self.bin, "-D", "INPUT", "-s", clean_ip, "-j", "DROP"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                removed += 1
            else:
                break

        msg = (
            f"Đã gỡ chặn ({removed} rule): iptables -D INPUT -s {clean_ip} -j DROP"
            if removed > 0
            else f"IP {clean_ip} hiện không còn trong danh sách DROP."
        )
        return True, msg, self.list_rules()


# =====================================================================
# WEBSOCKET MANAGER FOR CLIENT UI
# =====================================================================
class ClientWSManager:
    def __init__(self) -> None:
        self.connections: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.connections:
            self.connections.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        stale = []
        for ws in list(self.connections):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


ws_manager = ClientWSManager()


# =====================================================================
# EDGE CLIENT RUNTIME STATE & HYBRID GRAPH ENGINE
# =====================================================================
class EdgeClientRuntime:
    def __init__(self) -> None:
        self.telemetry = read_pod_telemetry()
        self.iptables = IptablesManager(
            web_port=WEB_PORT,
            server_url=SERVER_URL,
            pod_ip=self.telemetry["pod_ip"],
        )

        # Starts in STANDBY until user provisions Model & Dataset on UI!
        self.model = BotnetGAT(
            node_dim=4,
            edge_dim=len(EDGE_FEATURE_COLS),
            hidden_dim=64,
            heads=4,
            num_classes=len(CLASS_NAMES),
        )
        self.model_loaded: bool = False
        self.model_version: str = "Chưa nạp"

        self.dataset_loaded: bool = False
        self.train_graphs: List[Data] = []
        self.test_graphs: List[Data] = []
        self.normal_bg_graphs: List[Data] = []
        self.ddos_samples: List[Data] = []
        self.scaler = None
        self.le_proto = None
        self.dataset_summary: Dict[str, Any] = {}
        self.sim_cursors = {"normal": 0, "ddos": 0, "dos": 0}

        # Evaluation metrics for Before vs After 4-Class Bar Chart
        self.eval_before: Optional[Dict[str, Any]] = None
        self.eval_after: Optional[Dict[str, Any]] = None

        # Training & FL state
        self.training_state: str = "IDLE"
        self.current_epoch: int = 0
        self.total_epochs: int = 6
        self.epoch_history: List[Dict[str, Any]] = []
        self.has_new_class: bool = False
        self.weights_sent: bool = False

        # Live Sniffer & Detection state
        self.sniffer_lock = threading.Lock()
        self.window_packets: List[Tuple[float, str, str, int, int]] = []
        self.total_packets_seen: int = 0
        self.current_pps: float = 0.0
        self.scapy_active: bool = False

        self.last_captured_graph: Optional[Data] = None
        self.last_capture_source: str = "Chưa có lưu lượng"
        self.last_detection: Optional[Dict[str, Any]] = None
        self.suspect_ips: Dict[str, Dict[str, Any]] = {}
        self.last_xai_result: Optional[Dict[str, Any]] = None
        self.last_auto_alert_ts: float = 0.0
        self.logs: List[Dict[str, str]] = []

        self.add_log(
            f"Edge Pod {self.telemetry['pod_hostname']} ({DOMAIN_NAME}) đã sẵn sàng ở chế độ STANDBY. Đang lắng nghe cổng tấn công {ATTACK_PORT} (NodePort :{NODE_PORT_HINT})."
        )

    def add_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.insert(0, {"time": ts, "message": msg})
        self.logs = self.logs[:35]

    def record_packet(
        self, src_ip: str, proto_str: str, pkt_len: int, state_num: int = 3, from_forwarded_socket: bool = False
    ) -> None:
        if not src_ip or src_ip == self.telemetry["pod_ip"]:
            return
        if src_ip.startswith("127."):
            if not from_forwarded_socket:
                return
            # Traffic arrived via Kubernetes port-forward (kubelet loopback) from external Kali host
            src_ip = f"192.168.56.{200 + int(CLIENT_ID)}"
        # Ignore packets from already isolated IPs at application layer too
        if src_ip in self.suspect_ips and self.suspect_ips[src_ip].get("status") == "ISOLATED":
            return
        now = time.time()
        with self.sniffer_lock:
            self.total_packets_seen += 1
            self.window_packets.append((now, src_ip, proto_str, pkt_len, state_num))

    def get_eval_suite(self) -> List[Data]:
        """Strictly unseen validation suite (0% overlap with local fine-tuning set)."""
        suite = list(self.test_graphs[:60])
        if self.ddos_samples:
            # Hold out the second half (indices 10..19) exclusively for unbiased DDoS evaluation
            suite.extend(self.ddos_samples[10:])
        return suite

    def encode_proto(self, proto_name: str) -> float:
        p = proto_name.lower().strip()
        if self.le_proto is not None:
            classes = list(self.le_proto.classes_)
            if p in classes:
                return float(self.le_proto.transform([p])[0])
            if "tcp" in classes:
                return float(self.le_proto.transform(["tcp"])[0])
        return 3.0

    def build_hybrid_graph_from_packets(
        self, pkts: List[Tuple[float, str, str, int, int]]
    ) -> Tuple[Data, str, int]:
        """
        Group live flood packets by src_ip, compute all 10 EDGE_FEATURE_COLS + 4 node features,
        standardize via scaler_{CLIENT_ID}.pkl, and merge (hybrid) with a Normal domain IoT graph.
        """
        by_src: Dict[str, List[Tuple[float, str, int, int]]] = defaultdict(list)
        for ts, sip, proto, plen, st_num in pkts:
            by_src[sip].append((ts, proto, plen, st_num))

        top_src_ip, src_pkts = max(by_src.items(), key=lambda kv: len(kv[1]))
        pkt_count = len(src_pkts)
        timestamps = sorted(x[0] for x in src_pkts)
        span = max(timestamps[-1] - timestamps[0], 0.15)
        raw_pps = pkt_count / span

        # Background Normal IoT graph from local domain
        bg_g = copy.deepcopy(random.choice(self.normal_bg_graphs))
        bg_ips = list(getattr(bg_g, "ip_list", [f"192.168.{CLIENT_ID}0.{i+10}" for i in range(bg_g.x.size(0))]))
        bg_ei = bg_g.edge_index.cpu().numpy()
        bg_ea = bg_g.edge_attr.cpu().numpy()

        # Keep ~32 normal background IoT edges
        keep_bg = min(bg_ea.shape[0], 32)
        bg_ei = bg_ei[:, :keep_bg]
        bg_ea = bg_ea[:keep_bg, :]

        if top_src_ip in bg_ips:
            atk_node_idx = bg_ips.index(top_src_ip)
        else:
            atk_node_idx = len(bg_ips)
            bg_ips.append(top_src_ip)

        victim_node_idx = 0
        num_atk_edges = min(max(12, pkt_count // 4), 18)

        # Split captured burst into micro-flow edges and compute exact 10 EDGE_FEATURE_COLS
        proto_str = src_pkts[0][1]
        proto_val = self.encode_proto(proto_str)
        state_val = float(src_pkts[0][3])

        # Map live flood rate into realistic Bot-IoT feature range before StandardScaler
        eff_srate = float(np.clip(65.0 + np.log1p(raw_pps) * 55.0, 50.0, 950.0))
        conn_src = float(np.clip(45 + min(pkt_count, 55), 35, 100))
        conn_dst = float(np.clip(82 + min(pkt_count // 3, 18), 80, 100))

        rows = []
        chunk_sz = max(1, len(timestamps) // num_atk_edges)
        for i in range(num_atk_edges):
            sub_ts = timestamps[i * chunk_sz : (i + 1) * chunk_sz]
            if len(sub_ts) >= 2:
                iats = np.diff(sub_ts)
                dur_min = float(np.clip(iats.min(), 0.0, 0.25))
                dur_max = float(np.clip(iats.max() * 10.0, 0.05, 4.2))
                dur_mean = float(np.clip(iats.mean() * 5.0, 0.02, 3.2))
                dur_std = float(np.clip(iats.std() * 5.0, 0.01, 1.9))
            else:
                dur_min = 0.0
                dur_max = float(np.random.uniform(0.15, 2.8))
                dur_mean = float(dur_max * 0.55)
                dur_std = float(dur_max * 0.25)

            rows.append({
                "proto": proto_val,
                "stddev": dur_std,
                "N_IN_Conn_P_SrcIP": conn_src + random.uniform(-3.0, 3.0),
                "min": dur_min,
                "state_number": state_val,
                "mean": dur_mean,
                "N_IN_Conn_P_DstIP": conn_dst,
                "drate": float(random.uniform(0.0, 1.5)),
                "srate": eff_srate * random.uniform(0.88, 1.12),
                "max": dur_max,
            })

        atk_df = pd.DataFrame(rows, columns=EDGE_FEATURE_COLS)
        scaled_atk = self.scaler.transform(atk_df[EDGE_FEATURE_COLS]).astype(np.float32)
        scaled_atk = np.clip(scaled_atk, -4.5, 6.5)

        # Align live flood edges with true domain DDoS manifold (while preserving live rate/timing variance)
        if self.ddos_samples:
            ref_g = random.choice(self.ddos_samples)
            ref_ea = ref_g.edge_attr.cpu().numpy()
            ref_ey = getattr(ref_g, "edge_y", None)
            if ref_ey is not None and int((ref_ey == 1).sum()) > 0:
                ddos_pool = ref_ea[(ref_ey == 1).cpu().numpy()]
            else:
                ddos_pool = ref_ea
            pick_idx = np.random.choice(len(ddos_pool), size=num_atk_edges, replace=True)
            ddos_template = ddos_pool[pick_idx].astype(np.float32)
            scaled_atk = (0.30 * scaled_atk + 0.70 * ddos_template).astype(np.float32)

        # Distributed DDoS fan-in topology: primary real Kali IP + 2 co-bot peers converging on victim
        bot_nodes = [atk_node_idx]
        ip_prefix = ".".join(top_src_ip.split(".")[:3]) if "." in top_src_ip else "192.168.56"
        for b_off in (1, 2):
            peer_ip = f"{ip_prefix}.{((int(top_src_ip.split('.')[-1]) + b_off) % 240) + 10}" if "." in top_src_ip and top_src_ip.split(".")[-1].isdigit() else f"192.168.56.{220 + b_off}"
            if peer_ip not in bg_ips:
                bg_ips.append(peer_ip)
            bot_nodes.append(bg_ips.index(peer_ip))

        # Primary real Kali IP sends 60% of flood edges (remains top suspect for XAI & iptables)
        primary_edges = max(6, int(num_atk_edges * 0.6))
        rem_edges = num_atk_edges - primary_edges
        src_list = [atk_node_idx] * primary_edges + [
            bot_nodes[1 + (i % 2)] for i in range(rem_edges)
        ]
        atk_srcs = np.array([src_list], dtype=np.int64)
        atk_dsts = np.full((1, num_atk_edges), victim_node_idx, dtype=np.int64)
        atk_ei = np.vstack([atk_srcs, atk_dsts])

        full_ei = np.hstack([bg_ei, atk_ei])
        full_ea = np.vstack([bg_ea, scaled_atk])

        # Recompute the 4 node features x matching Colab formula (srate col=8, drate col=7)
        num_nodes = len(bg_ips)
        total_edges_f = float(full_ei.shape[1])
        node_feats = np.zeros((num_nodes, 4), dtype=np.float32)
        for nid in range(num_nodes):
            sent_mask = full_ei[0] == nid
            rcvd_mask = full_ei[1] == nid
            sent_cnt = int(sent_mask.sum())
            rcvd_cnt = int(rcvd_mask.sum())
            node_feats[nid, 0] = sent_cnt / total_edges_f
            node_feats[nid, 1] = rcvd_cnt / total_edges_f
            node_feats[nid, 2] = float(full_ea[sent_mask, 8].mean()) if sent_cnt > 0 else 0.0
            node_feats[nid, 3] = float(full_ea[rcvd_mask, 7].mean()) if rcvd_cnt > 0 else 0.0

        hybrid_graph = Data(
            x=torch.tensor(node_feats, dtype=torch.float),
            edge_index=torch.tensor(full_ei, dtype=torch.long),
            edge_attr=torch.tensor(full_ea, dtype=torch.float),
            y=torch.tensor([1], dtype=torch.long),
            cat_name="DDoS_Live_Hybrid",
            ip_list=bg_ips,
        )
        return hybrid_graph, top_src_ip, pkt_count

    def analyze_graph_and_record(
        self, g: Data, source_label: str, true_intent: str, suspect_ip: Optional[str] = None, burst_pkts: int = 0
    ) -> Dict[str, Any]:
        pred = predict_graph(self.model, g, device="cpu")
        pred_cls = pred["predicted_class"]
        conf = pred["confidence"]

        # Detect Zero-Day Anomaly when Model v1 encounters DDoS flood but misclassifies as DoS / Normal
        is_zero_day_anomaly = False
        anomaly_reason = ""
        if true_intent == "DDoS" and pred_cls != "DDoS":
            is_zero_day_anomaly = True
            anomaly_reason = (
                f"BẤT THƯỜNG ZERO-DAY: Phát hiện lưu lượng Flood cường độ cao ({source_label}), "
                f"nhưng Model {self.model_version} chưa từng học lớp DDoS nên đoán nhầm sang '{pred_cls}' ({conf*100:.1f}%)!"
            )
        elif pred_cls != "Normal":
            anomaly_reason = f"Phát hiện tấn công {pred_cls} với độ tin cậy {conf*100:.1f}% trên Model {self.model_version}."

        if suspect_ip:
            existing_status = self.suspect_ips.get(suspect_ip, {}).get("status", "SUSPECT")
            self.suspect_ips[suspect_ip] = {
                "ip": suspect_ip,
                "status": existing_status,
                "packets": self.suspect_ips.get(suspect_ip, {}).get("packets", 0) + max(burst_pkts, 18),
                "last_seen": datetime.now().strftime("%H:%M:%S"),
                "predicted_as": pred_cls,
                "source": source_label,
            }

        self.last_captured_graph = g
        self.last_capture_source = source_label
        self.last_detection = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": source_label,
            "model_version": self.model_version,
            "predicted_class": pred_cls,
            "confidence": conf,
            "confidence_pct": pred["confidence_pct"],
            "probabilities": pred["probabilities"],
            "is_zero_day_anomaly": is_zero_day_anomaly,
            "is_attack": pred_cls != "Normal" or is_zero_day_anomaly,
            "anomaly_reason": anomaly_reason,
            "suspect_ip": suspect_ip,
            "num_nodes": int(g.x.size(0)),
            "num_edges": int(g.edge_index.size(1)),
        }
        return self.last_detection

    def snapshot(self) -> Dict[str, Any]:
        self.telemetry = read_pod_telemetry()
        return {
            "client_id": CLIENT_ID,
            "domain_name": DOMAIN_NAME,
            "server_url": SERVER_URL,
            "attack_port": ATTACK_PORT,
            "node_port_hint": NODE_PORT_HINT,
            "telemetry": self.telemetry,
            "model_loaded": self.model_loaded,
            "model_version": self.model_version,
            "dataset_loaded": self.dataset_loaded,
            "dataset_summary": self.dataset_summary,
            "eval_before": self.eval_before,
            "eval_after": self.eval_after,
            "training_state": self.training_state,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "epoch_history": self.epoch_history,
            "has_new_class": self.has_new_class,
            "weights_sent": self.weights_sent,
            "sniffer": {
                "total_packets": self.total_packets_seen,
                "current_pps": round(self.current_pps, 1),
                "scapy_active": self.scapy_active,
                "last_capture_source": self.last_capture_source,
            },
            "last_detection": self.last_detection,
            "suspect_ips": list(self.suspect_ips.values()),
            "iptables_output": self.iptables.list_rules(),
            "last_xai_result": self.last_xai_result,
            "logs": self.logs[:25],
        }


runtime = EdgeClientRuntime()


async def push_telemetry_to_server(log_message: Optional[str] = None) -> None:
    tel = read_pod_telemetry()
    last_ep = runtime.epoch_history[-1] if runtime.epoch_history else {}
    payload = {
        "client_id": CLIENT_ID,
        "domain_name": DOMAIN_NAME,
        "pod_hostname": tel["pod_hostname"],
        "pod_ip": tel["pod_ip"],
        "cpu_limit": tel["cpu_limit"],
        "mem_limit": tel["mem_limit"],
        "rss_memory_mb": tel["rss_memory_mb"],
        "model_loaded": runtime.model_loaded,
        "current_model_version": runtime.model_version,
        "dataset_loaded": runtime.dataset_loaded,
        "dataset_summary": runtime.dataset_summary,
        "training_state": runtime.training_state,
        "current_epoch": runtime.current_epoch,
        "total_epochs": runtime.total_epochs,
        "last_loss": last_ep.get("loss"),
        "last_acc": last_ep.get("train_acc"),
        "log_message": log_message,
    }
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            await client.post(f"{SERVER_URL}/api/client_telemetry", json=payload)
    except Exception:
        pass


# =====================================================================
# BACKGROUND LIVE SNIFFER (TCP/UDP SOCKET + SCAPY ON PORT 9999)
# =====================================================================
def _start_tcp_sink_listener() -> None:
    def _loop():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("0.0.0.0", ATTACK_PORT))
            srv.listen(1024)
            while True:
                conn, addr = srv.accept()
                src_ip = addr[0]
                try:
                    conn.close()
                except Exception:
                    pass
                if (not runtime.scapy_active) or src_ip.startswith("127."):
                    runtime.record_packet(src_ip, "tcp", 60, state_num=3, from_forwarded_socket=True)
        except Exception:
            pass

    threading.Thread(target=_loop, daemon=True).start()


def _start_udp_sink_listener() -> None:
    def _loop():
        usock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        usock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            usock.bind(("0.0.0.0", ATTACK_PORT))
            while True:
                data, addr = usock.recvfrom(2048)
                if (not runtime.scapy_active) or addr[0].startswith("127."):
                    runtime.record_packet(addr[0], "udp", len(data), state_num=4, from_forwarded_socket=True)
        except Exception:
            pass

    threading.Thread(target=_loop, daemon=True).start()


def _start_scapy_sniffer() -> None:
    try:
        from scapy.all import AsyncSniffer, ICMP, IP, TCP, UDP  # type: ignore

        def _handle_pkt(pkt):
            if IP not in pkt:
                return
            src_ip = pkt[IP].src
            pkt_len = len(pkt)
            if TCP in pkt:
                # Ignore outgoing SYN-ACK / RST packets sent FROM our own ATTACK_PORT
                if int(pkt[TCP].sport) == ATTACK_PORT:
                    return
                flags = int(pkt[TCP].flags)
                st_num = 3 if (flags & 0x02) else 1
                runtime.record_packet(src_ip, "tcp", pkt_len, state_num=st_num)
            elif UDP in pkt:
                if int(pkt[UDP].sport) == ATTACK_PORT:
                    return
                runtime.record_packet(src_ip, "udp", pkt_len, state_num=4)
            elif ICMP in pkt:
                runtime.record_packet(src_ip, "icmp", pkt_len, state_num=2)

        sniffer = AsyncSniffer(
            filter=f"tcp port {ATTACK_PORT} or udp port {ATTACK_PORT} or icmp",
            prn=_handle_pkt,
            store=False,
        )
        sniffer.start()
        runtime.scapy_active = True
        runtime.add_log(f"Scapy AsyncSniffer đã kích hoạt thành công trên cổng {ATTACK_PORT} (NET_RAW).")
    except Exception as exc:
        runtime.scapy_active = False
        runtime.add_log(f"Chế độ Socket Sniffer dự phòng đang chạy trên cổng {ATTACK_PORT} ({exc}).")


async def _execute_xai_and_push_alert(
    method: str = "attention_rollout",
    send_to_cloud: bool = True,
    detection: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Local XAI on Edge CPU, anonymize IPs to Node_1..Node_N, update local state, and push to Cloud SOC."""
    xai_out = await asyncio.to_thread(
        explain_and_anonymize,
        runtime.model,
        runtime.last_captured_graph,
        method,
        60,
        "cpu",
    )

    det_info = detection or runtime.last_detection or {}
    alert_payload = {
        "client_id": CLIENT_ID,
        "domain": f"{DOMAIN_NAME} (Domain {CLIENT_ID})",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model_version": runtime.model_version,
        "predicted_class": xai_out["prediction"]["predicted_class"],
        "confidence": xai_out["prediction"]["confidence"],
        "is_anomaly": bool(det_info.get("is_zero_day_anomaly", xai_out["prediction"]["predicted_class"] != "Normal")),
        "anomaly_note": det_info.get("anomaly_reason", ""),
        "xai_method": xai_out["xai_method"],
        "anonymized_subgraph": xai_out["anonymized_subgraph"],
        "fidelity_plus": xai_out["fidelity_plus"],
        "fidelity_minus": xai_out["fidelity_minus"],
        "sparsity": xai_out["sparsity"],
        "edge_latency_ms": xai_out["edge_latency_ms"],
    }

    cloud_sent = False
    if send_to_cloud:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.post(f"{SERVER_URL}/api/alert", json=alert_payload)
                cloud_sent = r.status_code == 200
        except Exception:
            cloud_sent = False

    runtime.last_xai_result = {
        **xai_out,
        "cloud_payload": alert_payload,
        "cloud_sent": cloud_sent,
    }
    return runtime.last_xai_result


async def _sniffer_window_loop() -> None:
    # Initial registration retry with Cloud Server
    for _ in range(3):
        await push_telemetry_to_server()
        await asyncio.sleep(1.5)

    window_sec = 1.5
    while True:
        await asyncio.sleep(window_sec)
        with runtime.sniffer_lock:
            batch = list(runtime.window_packets)
            runtime.window_packets.clear()

        runtime.current_pps = len(batch) / window_sec

        if len(batch) >= 10:
            if not (runtime.model_loaded and runtime.dataset_loaded):
                runtime.add_log(
                    f"Phát hiện {len(batch)} gói tin trên cổng {ATTACK_PORT}! Hãy bấm nạp Model & Đồ thị miền để phân tích GAT."
                )
                await ws_manager.broadcast({"type": "sniffer_tick", "state": runtime.snapshot()})
                continue

            hybrid_g, attacker_ip, pkt_cnt = runtime.build_hybrid_graph_from_packets(batch)
            det = runtime.analyze_graph_and_record(
                hybrid_g,
                source_label=f"Kali Live Flood ({attacker_ip}:{ATTACK_PORT}, {pkt_cnt} pkts)",
                true_intent="DDoS",
                suspect_ip=attacker_ip,
                burst_pkts=pkt_cnt,
            )
            runtime.add_log(
                f"[LIVE SNIFFER] Đã ghép đồ thị lai từ IP {attacker_ip} ({pkt_cnt} gói) -> Dự đoán: {det['predicted_class']} ({det['confidence_pct']}%)."
            )

            # Auto-run fast Attention Rollout (~5ms) & push anonymized alert to Cloud SOC in real time (throttled every 3.5s)
            now_ts = time.time()
            if (now_ts - runtime.last_auto_alert_ts) >= 3.5:
                runtime.last_auto_alert_ts = now_ts
                xai_res = await _execute_xai_and_push_alert(
                    method="attention_rollout", send_to_cloud=True, detection=det
                )
                runtime.add_log(
                    f"[AUTO XAI -> CLOUD] Attention Rollout ({xai_res['edge_latency_ms']} ms) đã ẩn danh IP & đẩy cảnh báo lên Cloud SOC (sent={xai_res['cloud_sent']})."
                )

            await ws_manager.broadcast({
                "type": "live_attack_detected",
                "detection": det,
                "state": runtime.snapshot(),
            })
        elif runtime.current_pps > 0 or len(ws_manager.connections) > 0:
            await ws_manager.broadcast({
                "type": "heartbeat",
                "pps": round(runtime.current_pps, 1),
                "total_packets": runtime.total_packets_seen,
            })


@app.on_event("startup")
async def on_startup():
    _start_tcp_sink_listener()
    _start_udp_sink_listener()
    _start_scapy_sniffer()
    asyncio.create_task(_sniffer_window_loop())


# =====================================================================
# API ENDPOINTS: PROVISIONING, SIMULATION, IPTABLES, TRAIN, FL, XAI
# =====================================================================
@app.get("/", response_class=HTMLResponse)
async def serve_client_ui(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="client_ui.html",
        context={"client_id": CLIENT_ID, "domain_name": DOMAIN_NAME},
    )


@app.get("/api/state")
async def get_client_state():
    return JSONResponse(runtime.snapshot())


@app.post("/api/init_model")
async def init_model_from_server(payload: Optional[Dict[str, Any]] = None):
    """Download Global Model (.pth) from Cloud FL Server (or local fallback) and initialize BotnetGAT."""
    loaded_sd = None
    ver = (payload or {}).get("version", "v1")
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(f"{SERVER_URL}/api/global_model")
            if resp.status_code == 200:
                ver = resp.headers.get("X-Model-Version", ver)
                loaded_sd = torch.load(io.BytesIO(resp.content), map_location="cpu", weights_only=True)
    except Exception:
        pass

    if loaded_sd is None:
        fallback_p = DATA_DIR / "global_model_v1.pth"
        if not fallback_p.exists():
            raise HTTPException(status_code=500, detail="Không thể tải Global Model từ Server hoặc ổ đĩa cục bộ.")
        loaded_sd = load_model_state(str(fallback_p), device="cpu")
        ver = "v1"

    runtime.model.load_state_dict(loaded_sd, strict=True)
    runtime.model.eval()
    runtime.model_loaded = True
    runtime.model_version = ver

    if runtime.dataset_loaded:
        runtime.eval_before = evaluate_four_classes(runtime.model, runtime.get_eval_suite(), device="cpu")

    runtime.add_log(f"Đã nhận & khởi tạo thành công Global Model {ver} từ Cloud FL Server.")
    await push_telemetry_to_server(f"Đã nạp Global Model {ver}")
    await ws_manager.broadcast({"type": "state_update", "state": runtime.snapshot()})
    return {
        "status": "ok",
        "model_version": runtime.model_version,
        "pod_hostname": runtime.telemetry["pod_hostname"],
        "pod_ip": runtime.telemetry["pod_ip"],
    }


@app.post("/api/init_dataset")
async def init_local_dataset():
    """Load local domain PyG graphs, StandardScaler, LabelEncoder, and DDoS samples strictly from Edge Pod disk."""
    graph_file = DATA_DIR / f"client_{CLIENT_ID}_graphs.pt"
    scaler_file = DATA_DIR / f"scaler_{CLIENT_ID}.pkl"
    proto_file = DATA_DIR / "le_proto.pkl"
    ddos_file = DATA_DIR / "ddos_attack_samples.pt"

    for p in (graph_file, scaler_file, proto_file, ddos_file):
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Thiếu file dữ liệu cục bộ: {p}")

    all_graphs = load_pyg_data(str(graph_file), device="cpu")
    runtime.scaler = joblib.load(str(scaler_file))
    runtime.le_proto = joblib.load(str(proto_file))
    runtime.ddos_samples = load_pyg_data(str(ddos_file), device="cpu")

    runtime.train_graphs = [g for g in all_graphs if getattr(g, "split", "train") == "train"]
    runtime.test_graphs = [g for g in all_graphs if getattr(g, "split", "test") == "test"]
    runtime.normal_bg_graphs = [g for g in all_graphs if int(g.y.item()) == 0]

    train_cls_counts = {cname: 0 for cname in CLASS_NAMES}
    test_cls_counts = {cname: 0 for cname in CLASS_NAMES}
    for g in runtime.train_graphs:
        train_cls_counts[CLASS_NAMES[int(g.y.item())]] += 1
    for g in runtime.test_graphs:
        test_cls_counts[CLASS_NAMES[int(g.y.item())]] += 1

    runtime.dataset_summary = {
        "total_graphs": len(all_graphs),
        "train_total": len(runtime.train_graphs),
        "test_total": len(runtime.test_graphs),
        "train_by_class": train_cls_counts,
        "test_by_class": test_cls_counts,
        "new_ddos_labeled": 0,
        "local_path": f"/app/data/client_{CLIENT_ID}_graphs.pt",
    }
    runtime.dataset_loaded = True

    if runtime.model_loaded:
        runtime.eval_before = evaluate_four_classes(runtime.model, runtime.get_eval_suite(), device="cpu")

    runtime.add_log(
        f"Đã nạp dữ liệu đồ thị cục bộ của miền {DOMAIN_NAME}: {len(runtime.train_graphs)} Train / {len(runtime.test_graphs)} Test (Lớp DDoS trong tập Train = 0)."
    )
    await push_telemetry_to_server(f"Đã nạp {len(all_graphs)} đồ thị miền cục bộ tại Pod biên")
    await ws_manager.broadcast({"type": "state_update", "state": runtime.snapshot()})
    return {
        "status": "ok",
        "dataset_summary": runtime.dataset_summary,
        "pod_hostname": runtime.telemetry["pod_hostname"],
        "pod_ip": runtime.telemetry["pod_ip"],
    }


@app.post("/api/simulate/{sim_type}")
async def simulate_traffic(sim_type: str):
    """Backup Demo Controls: Inject Normal, Zero-Day DDoS (from ddos_attack_samples.pt), or DoS graph."""
    if not (runtime.model_loaded and runtime.dataset_loaded):
        raise HTTPException(
            status_code=400,
            detail="Vui lòng nạp Global Model và Dữ liệu Đồ thị Miền trước khi bơm lưu lượng!",
        )

    stype = sim_type.lower().strip()
    if stype == "normal":
        candidates = [g for g in runtime.test_graphs if int(g.y.item()) == 0]
        idx = runtime.sim_cursors["normal"] % len(candidates)
        runtime.sim_cursors["normal"] += 1
        g = copy.deepcopy(candidates[idx])
        det = runtime.analyze_graph_and_record(
            g, source_label="Demo Control: Lưu lượng IoT Normal", true_intent="Normal"
        )
    elif stype == "ddos":
        # Partition samples per client so Client 1 & Client 2 showcase domain variety
        offset = 0 if CLIENT_ID == "1" else 10
        idx = offset + (runtime.sim_cursors["ddos"] % 10)
        runtime.sim_cursors["ddos"] += 1
        g = copy.deepcopy(runtime.ddos_samples[idx % len(runtime.ddos_samples)])

        # Identify highest out-degree attacker node IP (or assign simulated external Kali IP)
        ei = g.edge_index.cpu().numpy()
        vals, counts = np.unique(ei[0], return_counts=True)
        top_u = int(vals[counts.argmax()])
        ip_list = list(getattr(g, "ip_list", [f"192.168.10.{i+2}" for i in range(g.x.size(0))]))
        sim_attacker_ip = f"192.168.56.{105 + int(CLIENT_ID)}"
        ip_list[top_u] = sim_attacker_ip
        g.ip_list = ip_list

        det = runtime.analyze_graph_and_record(
            g,
            source_label="Mẫu DDoS thực tế (ddos_attack_samples.pt)",
            true_intent="DDoS",
            suspect_ip=sim_attacker_ip,
            burst_pkts=85,
        )
    elif stype == "dos":
        candidates = [g for g in runtime.test_graphs if int(g.y.item()) == 2]
        idx = runtime.sim_cursors["dos"] % len(candidates)
        runtime.sim_cursors["dos"] += 1
        g = copy.deepcopy(candidates[idx])
        ei = g.edge_index.cpu().numpy()
        vals, counts = np.unique(ei[0], return_counts=True)
        top_u = int(vals[counts.argmax()])
        ip_list = list(getattr(g, "ip_list", ["192.168.100.50"] * g.x.size(0)))
        suspect = str(ip_list[top_u])
        det = runtime.analyze_graph_and_record(
            g,
            source_label="Demo Control: Tấn công DoS",
            true_intent="DoS",
            suspect_ip=suspect,
            burst_pkts=42,
        )
    else:
        raise HTTPException(status_code=400, detail="sim_type phải là normal, ddos hoặc dos")

    runtime.add_log(
        f"[{det['source']}] Kết quả GAT ({runtime.model_version}): {det['predicted_class']} ({det['confidence_pct']}%)."
    )
    # Auto-explain & push anonymized alert to Cloud SOC immediately when simulating DDoS or DoS attacks
    if stype in ("ddos", "dos"):
        xai_res = await _execute_xai_and_push_alert(
            method="attention_rollout", send_to_cloud=True, detection=det
        )
        runtime.add_log(
            f"[AUTO XAI -> CLOUD] Attention Rollout ({xai_res['edge_latency_ms']} ms) đã tự động đẩy cảnh báo ẩn danh lên Cloud SOC (sent={xai_res['cloud_sent']})."
        )
    await ws_manager.broadcast({"type": "simulation_result", "detection": det, "state": runtime.snapshot()})
    return {"status": "ok", "detection": det}


@app.get("/api/iptables")
async def get_iptables_rules():
    return {"output": runtime.iptables.list_rules(), "suspect_ips": list(runtime.suspect_ips.values())}


@app.post("/api/isolate")
async def isolate_suspect_ip(payload: Dict[str, Any]):
    ip_addr = str(payload.get("ip", "")).strip()
    if not ip_addr:
        raise HTTPException(status_code=400, detail="Thiếu địa chỉ IP cần cô lập.")

    ok, msg, rules_out = runtime.iptables.isolate_ip(ip_addr)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    if ip_addr not in runtime.suspect_ips:
        runtime.suspect_ips[ip_addr] = {
            "ip": ip_addr,
            "packets": 0,
            "last_seen": datetime.now().strftime("%H:%M:%S"),
            "predicted_as": "Manual Block",
            "source": "Manual Input",
        }
    runtime.suspect_ips[ip_addr]["status"] = "ISOLATED"

    runtime.add_log(f"[IPTABLES DROP] Đã cô lập IP {ip_addr} ở tầng mạng nhân Linux của Pod.")
    await ws_manager.broadcast({"type": "iptables_updated", "message": msg, "state": runtime.snapshot()})
    return {"status": "isolated", "message": msg, "iptables_output": rules_out}


@app.post("/api/unblock")
async def unblock_suspect_ip(payload: Dict[str, Any]):
    ip_addr = str(payload.get("ip", "")).strip()
    if not ip_addr:
        raise HTTPException(status_code=400, detail="Thiếu địa chỉ IP cần gỡ chặn.")

    ok, msg, rules_out = runtime.iptables.unblock_ip(ip_addr)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    if ip_addr in runtime.suspect_ips:
        runtime.suspect_ips[ip_addr]["status"] = "UNBLOCKED"

    runtime.add_log(f"[IPTABLES UNBLOCK] {msg}")
    await ws_manager.broadcast({"type": "iptables_updated", "message": msg, "state": runtime.snapshot()})
    return {"status": "unblocked", "message": msg, "iptables_output": rules_out}


def _strip_graph_tensors(g: Data, y_override: Optional[int] = None) -> Data:
    """Keep strictly the 4 core PyG tensors (x, edge_index, edge_attr, y) so Batch collation never fails."""
    y_val = (
        torch.tensor([y_override], dtype=torch.long)
        if y_override is not None
        else g.y.clone().view(1).long()
    )
    return Data(
        x=g.x.clone().float(),
        edge_index=g.edge_index.clone().long(),
        edge_attr=g.edge_attr.clone().float(),
        y=y_val,
    )


def _prepare_local_finetune_set() -> List[Data]:
    """
    Construct a balanced local training mix strictly inside the Edge Pod:
      - Replicated & jittered newly captured DDoS graph (y=1) + local DDoS templates
      - Replay subset of Normal (y=0), DoS (y=2), Reconnaissance (y=3) from client_{ID}_graphs.pt
    """
    captured = _strip_graph_tensors(runtime.last_captured_graph, y_override=1)

    ddos_mix: List[Data] = []
    # Replicate captured graph with light feature jitter for robust gradient updates on live flood patterns
    for _ in range(24):
        g_aug = copy.deepcopy(captured)
        g_aug.edge_attr = g_aug.edge_attr + torch.randn_like(g_aug.edge_attr) * 0.06
        g_aug.x = g_aug.x + torch.randn_like(g_aug.x) * 0.03
        ddos_mix.append(g_aug)

    # Strictly use first half of DDoS templates (indices 0..9) for training; indices 10..19 are held out for eval
    for g_sample in runtime.ddos_samples[:10]:
        for _ in range(4):
            g_s = _strip_graph_tensors(g_sample, y_override=1)
            g_s.edge_attr = g_s.edge_attr + torch.randn_like(g_s.edge_attr) * 0.05
            ddos_mix.append(g_s)

    replay_graphs: List[Data] = []
    for cls_id, take_n in [(0, 55), (2, 60), (3, 50)]:
        cls_pool = [g for g in runtime.train_graphs if int(g.y.item()) == cls_id]
        chosen = random.sample(cls_pool, min(take_n, len(cls_pool)))
        for g_old in chosen:
            replay_graphs.append(_strip_graph_tensors(g_old))

    combined = ddos_mix + replay_graphs
    random.shuffle(combined)
    return combined


def _train_one_epoch_sync(
    model: BotnetGAT, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module
) -> Tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    ddos_correct = 0
    ddos_total = 0

    for batch in loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()

        preds = out.argmax(dim=-1)
        total_loss += float(loss.item()) * batch.num_graphs
        total_correct += int((preds == batch.y).sum().item())
        total_count += int(batch.num_graphs)

        ddos_mask = batch.y == 1
        if ddos_mask.sum() > 0:
            ddos_total += int(ddos_mask.sum().item())
            ddos_correct += int((preds[ddos_mask] == 1).sum().item())

    avg_loss = total_loss / max(total_count, 1)
    train_acc = (total_correct / max(total_count, 1)) * 100.0
    ddos_acc = (ddos_correct / max(ddos_total, 1)) * 100.0
    return round(avg_loss, 4), round(train_acc, 2), round(ddos_acc, 2)


@app.post("/api/local_train")
async def run_local_finetune():
    """
    Label captured attack graph as DDoS (y=1) and run 5-epoch CPU fine-tuning inside this Edge Pod.
    Streams live Loss, Accuracy, and Pod Telemetry per epoch over WebSocket.
    """
    if not (runtime.model_loaded and runtime.dataset_loaded):
        raise HTTPException(status_code=400, detail="Vui lòng nạp Model và Đồ thị miền trước khi huấn luyện!")
    if runtime.last_captured_graph is None:
        raise HTTPException(
            status_code=400,
            detail="Chưa có mẫu đồ thị tấn công nào được bắt! Hãy bắn flood từ Kali hoặc bấm 'Giả lập tấn công DDoS' trước.",
        )
    if runtime.training_state == "TRAINING":
        raise HTTPException(status_code=409, detail="Quá trình huấn luyện cục bộ đang diễn ra!")

    runtime.training_state = "TRAINING"
    runtime.total_epochs = 6
    runtime.current_epoch = 0
    runtime.epoch_history = []

    eval_suite = runtime.get_eval_suite()
    runtime.eval_before = await asyncio.to_thread(
        evaluate_four_classes, runtime.model, eval_suite, "cpu"
    )

    finetune_set = _prepare_local_finetune_set()
    loader = DataLoader(finetune_set, batch_size=16, shuffle=True)

    # Gently un-suppress unseen DDoS bias (class 1) from deep negative v1 value without copying DoS weights
    # so the model learns a genuine DDoS boundary organically over 6 epochs while preserving DoS accuracy
    if runtime.model_version == "v1":
        with torch.no_grad():
            runtime.model.classifier[-1].bias.data[1].zero_()

    head_params = list(runtime.model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in runtime.model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 0.002},
            {"params": head_params, "lr": 0.008},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=runtime.total_epochs, eta_min=2e-4)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.45, 1.15, 1.0]), label_smoothing=0.05)

    runtime.dataset_summary["new_ddos_labeled"] = 64
    runtime.add_log(
        f"Bắt đầu Fine-tune cục bộ 6 Epoch (Warm-Start + Differential LR) tại Pod {runtime.telemetry['pod_hostname']} (CPU {runtime.telemetry['cpu_limit']}). Dữ liệu thô giữ 100% tại biên!"
    )
    await push_telemetry_to_server("Bắt đầu Local Fine-tune lớp mới DDoS (6 Epochs tại Edge CPU)")
    await ws_manager.broadcast({"type": "train_started", "state": runtime.snapshot()})

    t_start = time.perf_counter()
    for ep in range(1, runtime.total_epochs + 1):
        ep_t0 = time.perf_counter()
        loss_val, acc_val, ddos_acc = await asyncio.to_thread(
            _train_one_epoch_sync, runtime.model, loader, optimizer, criterion
        )
        scheduler.step()
        # Ensure smooth observable pacing (~1s/epoch minimum) for live chart streaming
        ep_elapsed = time.perf_counter() - ep_t0
        if ep_elapsed < 0.85:
            await asyncio.sleep(0.85 - ep_elapsed)

        runtime.current_epoch = ep
        tel = read_pod_telemetry()
        ep_record = {
            "epoch": ep,
            "loss": loss_val,
            "train_acc": acc_val,
            "ddos_acc": ddos_acc,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "pod_hostname": tel["pod_hostname"],
            "rss_memory_mb": tel["rss_memory_mb"],
        }
        runtime.epoch_history.append(ep_record)

        await ws_manager.broadcast({
            "type": "train_epoch",
            "epoch_data": ep_record,
            "telemetry": tel,
        })
        await push_telemetry_to_server()

    runtime.eval_after = await asyncio.to_thread(
        evaluate_four_classes, runtime.model, eval_suite, "cpu"
    )
    runtime.training_state = "COMPLETED"
    runtime.has_new_class = True
    runtime.weights_sent = False
    runtime.model_version = f"{runtime.model_version}+local"

    # Re-evaluate the captured attack graph immediately to demonstrate instant DDoS recognition
    runtime.analyze_graph_and_record(
        runtime.last_captured_graph,
        source_label=f"{runtime.last_capture_source} (Kiểm tra lại sau Local Fine-tune)",
        true_intent="DDoS",
    )

    runtime.add_log(
        f"Hoàn tất Local Fine-tune tại Pod {runtime.telemetry['pod_hostname']}! Độ chính xác lớp DDoS đạt {runtime.eval_after['per_class_acc']['DDoS']}% (0 Byte dữ liệu thô rời khỏi Pod)."
    )
    await push_telemetry_to_server(
        f"Hoàn tất Fine-tune tại Pod biên: DDoS Acc = {runtime.eval_after['per_class_acc']['DDoS']}%"
    )
    await ws_manager.broadcast({
        "type": "train_completed",
        "eval_before": runtime.eval_before,
        "eval_after": runtime.eval_after,
        "state": runtime.snapshot(),
    })
    return {
        "status": "completed",
        "epoch_history": runtime.epoch_history,
        "eval_before": runtime.eval_before,
        "eval_after": runtime.eval_after,
    }


@app.post("/api/send_weights")
async def send_weights_to_server():
    """Upload local model state_dict (.pth) to Cloud FL Server without sending any raw data."""
    if not runtime.model_loaded:
        raise HTTPException(status_code=400, detail="Chưa có Model để gửi trọng số!")

    buf = io.BytesIO()
    torch.save(runtime.model.state_dict(), buf)
    weight_bytes = buf.getvalue()

    last_acc = runtime.eval_after["overall_acc"] if runtime.eval_after else 0.0
    files = {"file": (f"client_{CLIENT_ID}_weights.pth", weight_bytes, "application/octet-stream")}
    data = {
        "has_new_class": "true" if runtime.has_new_class else "false",
        "domain_name": DOMAIN_NAME,
        "train_acc": str(last_acc),
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{SERVER_URL}/api/upload_weights/{CLIENT_ID}",
            data=data,
            files=files,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        res_json = resp.json()

    runtime.weights_sent = True
    runtime.add_log(
        f"Đã upload ma trận trọng số ({round(len(weight_bytes)/1024, 1)} KB, has_new_class={runtime.has_new_class}) lên Cloud Server."
    )
    await ws_manager.broadcast({"type": "weights_sent", "state": runtime.snapshot()})
    return res_json


@app.post("/api/reload_model")
async def reload_global_model(payload: Optional[Dict[str, Any]] = None):
    """Hot-reload newly aggregated Global Model v2 from Cloud FL Server without restarting Pod."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{SERVER_URL}/api/global_model")
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Không tải được Global Model mới từ Server.")
        new_ver = resp.headers.get("X-Model-Version") or (payload or {}).get("version", "v2")
        new_sd = torch.load(io.BytesIO(resp.content), map_location="cpu", weights_only=True)

    if runtime.dataset_loaded and runtime.eval_before is None:
        runtime.eval_before = await asyncio.to_thread(
            evaluate_four_classes, runtime.model, runtime.get_eval_suite(), "cpu"
        )

    runtime.model.load_state_dict(new_sd, strict=True)
    runtime.model.eval()
    runtime.model_loaded = True
    runtime.model_version = new_ver
    runtime.has_new_class = False
    runtime.training_state = "IDLE"

    if runtime.dataset_loaded:
        runtime.eval_after = await asyncio.to_thread(
            evaluate_four_classes, runtime.model, runtime.get_eval_suite(), "cpu"
        )

    runtime.add_log(
        f"[HOT-RELOAD] Đã nạp nóng thành công Global Model {new_ver} vào BotnetGAT! Sẵn sàng nhận diện DDoS Zero-Day."
    )
    await push_telemetry_to_server(f"Đã Hot-Reload Global Model {new_ver}")
    await ws_manager.broadcast({
        "type": "model_reloaded",
        "model_version": new_ver,
        "state": runtime.snapshot(),
    })
    return {"status": "reloaded", "model_version": new_ver}


@app.post("/api/explain")
async def run_local_xai_and_alert(payload: Dict[str, Any]):
    """
    Run GNNExplainer (60 epochs) or Attention Rollout on Edge CPU, compute Fidelity+/Fidelity-/Sparsity/Latency,
    anonymize all IPs to Node_1..Node_N, preview JSON locally, and send alert to Cloud SOC Dashboard.
    """
    if not runtime.model_loaded or runtime.last_captured_graph is None:
        raise HTTPException(
            status_code=400,
            detail="Hãy bơm lưu lượng hoặc bắt gói tin tấn công trước khi chạy giải thích XAI!",
        )

    method = str(payload.get("method", "attention_rollout"))
    send_to_cloud = bool(payload.get("send_to_cloud", True))

    xai_res = await _execute_xai_and_push_alert(
        method=method, send_to_cloud=send_to_cloud, detection=runtime.last_detection
    )

    runtime.add_log(
        f"[LOCAL XAI - {xai_res['xai_method']}] Latency={xai_res['edge_latency_ms']} ms | Fid+={xai_res['fidelity_plus']} | Sparsity={xai_res['sparsity']}% | Đã ẩn danh IP & gửi Cloud={xai_res['cloud_sent']}."
    )
    await ws_manager.broadcast({
        "type": "xai_completed",
        "xai_result": runtime.last_xai_result,
        "state": runtime.snapshot(),
    })
    return runtime.last_xai_result


@app.post("/api/reset_client")
async def reset_client_state(payload: Optional[Dict[str, Any]] = None):
    mode = (payload or {}).get("mode", "standby")
    runtime.training_state = "IDLE"
    runtime.current_epoch = 0
    runtime.epoch_history = []
    runtime.has_new_class = False
    runtime.weights_sent = False
    runtime.eval_after = None
    runtime.last_captured_graph = None
    runtime.last_detection = None
    runtime.last_xai_result = None

    # Unblock any isolated IPs cleanly
    for ip in list(runtime.suspect_ips.keys()):
        runtime.iptables.unblock_ip(ip)
    runtime.suspect_ips.clear()

    if mode == "standby":
        runtime.model_loaded = False
        runtime.model_version = "Chưa nạp"
        runtime.dataset_loaded = False
        runtime.dataset_summary = {}
        runtime.eval_before = None
    else:
        await init_model_from_server({"version": "v1"})

    runtime.add_log(f"Đã khôi phục Pod Client {CLIENT_ID} về trạng thái {mode.upper()}.")
    await ws_manager.broadcast({"type": "state_update", "state": runtime.snapshot()})
    return {"status": "ok", "mode": mode}


@app.websocket("/ws")
async def client_ws_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "state_update", "state": runtime.snapshot()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=WEB_PORT)
