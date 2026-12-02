import asyncio
import copy
import io
import ipaddress
import json
import os
import random
import re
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
    build_novel_attack_graph,
    evaluate_four_classes,
    expand_model_classes,
    explain_and_anonymize,
    get_model_num_classes,
    infer_num_classes_from_state_dict,
    inspect_graph_forensics,
    load_model_state,
    load_pyg_data,
    normalize_class_names,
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
    title=f"Edge Client {CLIENT_ID} ({DOMAIN_NAME}) - Open-Set & Class-Incremental Federated GAT + XAI",
    version="3.0.0",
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
# EDGE CLIENT RUNTIME STATE & OPEN-SET / CLASS-INCREMENTAL ENGINE
# =====================================================================
class EdgeClientRuntime:
    def __init__(self) -> None:
        self.telemetry = read_pod_telemetry()
        self.iptables = IptablesManager(
            web_port=WEB_PORT,
            server_url=SERVER_URL,
            pod_ip=self.telemetry["pod_ip"],
        )

        # Starts in STANDBY with exact 4-class architecture matching global_model_v1.pth
        self.class_names: List[str] = list(CLASS_NAMES)
        self.custom_class_profiles: Dict[int, str] = {}
        self.learned_class_bank: Dict[int, List[Data]] = {}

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
        self.sim_cursors = {"normal": 0, "ddos": 0, "dos": 0, "udp_amp": 0, "xmas_stealth": 0}

        # Evaluation metrics across all active classes (4 -> 5 -> 6...)
        self.eval_before: Optional[Dict[str, Any]] = None
        self.eval_after: Optional[Dict[str, Any]] = None

        # Training & FL state
        self.training_state: str = "IDLE"
        self.current_epoch: int = 0
        self.total_epochs: int = 6
        self.epoch_history: List[Dict[str, Any]] = []
        self.has_new_class: bool = False
        self.last_trained_class_id: Optional[int] = None
        self.last_trained_class_name: Optional[str] = None
        self.weights_sent: bool = False

        # Live Sniffer & Detection state
        self.sniffer_lock = threading.Lock()
        # Tuple: (timestamp, src_ip, proto_str, pkt_len, state_num, tcp_flags)
        self.window_packets: List[Tuple[float, str, str, int, int, int]] = []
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
        self,
        src_ip: str,
        proto_str: str,
        pkt_len: int,
        state_num: int = 3,
        tcp_flags: int = 0x02,
        from_forwarded_socket: bool = False,
    ) -> None:
        if not src_ip or src_ip == self.telemetry["pod_ip"]:
            return
        if src_ip.startswith("127."):
            if not from_forwarded_socket:
                return
            src_ip = f"192.168.56.{200 + int(CLIENT_ID)}"
        if src_ip in self.suspect_ips and self.suspect_ips[src_ip].get("status") == "ISOLATED":
            return
        now = time.time()
        with self.sniffer_lock:
            self.total_packets_seen += 1
            self.window_packets.append((now, src_ip, proto_str, pkt_len, state_num, tcp_flags))

    def get_eval_suite(self, extra_class_profile: Optional[Tuple[int, str]] = None) -> List[Data]:
        """
        Strictly unseen validation suite (0% overlap with local fine-tuning set):
          - 60 held-out test graphs from client_{ID}_graphs.pt (Normal, DoS, Reconnaissance)
          - 10 held-out DDoS graphs from ddos_attack_samples.pt[10:]
          - 10 held-out unseen graphs per dynamically registered novel class (y >= 4) using test-only seeds 9000+
        """
        suite = list(self.test_graphs[:60])
        if self.ddos_samples:
            suite.extend(self.ddos_samples[10:])

        profiles_map = dict(self.custom_class_profiles)
        if extra_class_profile is not None:
            profiles_map[extra_class_profile[0]] = extra_class_profile[1]

        test_norm_pool = [g for g in self.test_graphs if int(g.y.item()) == 0] or self.normal_bg_graphs
        if test_norm_pool:
            for cls_idx in sorted(profiles_map.keys()):
                if cls_idx >= 4:
                    prof = profiles_map[cls_idx]
                    for i in range(10):
                        bg_g = test_norm_pool[i % len(test_norm_pool)]
                        g_eval = build_novel_attack_graph(
                            bg_graph=bg_g,
                            profile=prof,
                            label_id=cls_idx,
                            attacker_ip=f"192.168.56.{180 + i}",
                            raw_pps=260.0,
                            seed=9000 + cls_idx * 100 + i,
                        )
                        suite.append(g_eval)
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
        self, pkts: List[Tuple[float, str, str, int, int, int]]
    ) -> Tuple[Data, str, int, str]:
        """
        Multi-Profile Live Kali Sniffer -> Hybrid IoT Graph Builder:
          1. UDP Flood / Payload Amplification (e.g. hping3 --udp -d 600): preserves novel UDP asymmetric signature
          2. TCP Xmas / FIN / NULL / Payload Exploit (e.g. hping3 -F -P -U): preserves novel stealth flag signature
          3. Classic TCP SYN Flood (e.g. hping3 -S --flood): builds distributed fan-in DDoS hybrid graph
        """
        by_src: Dict[str, List[Tuple[float, str, int, int, int]]] = defaultdict(list)
        proto_counts: Dict[str, int] = defaultdict(int)
        abnormal_tcp_cnt = 0
        total_len = 0

        for ts, sip, proto, plen, st_num, tflags in pkts:
            by_src[sip].append((ts, proto, plen, st_num, tflags))
            proto_counts[proto] += 1
            total_len += plen
            # Detect Xmas (0x29), FIN-only (0x01), NULL (0x00), URG (0x20), or large TCP payload (>150B)
            if proto == "tcp" and (
                st_num == 8
                or (tflags & 0x20) != 0
                or (tflags & 0x01) != 0
                or tflags == 0
                or plen > 150
            ):
                abnormal_tcp_cnt += 1

        top_src_ip, src_pkts = max(by_src.items(), key=lambda kv: len(kv[1]))
        pkt_count = len(src_pkts)
        timestamps = sorted(x[0] for x in src_pkts)
        span = max(timestamps[-1] - timestamps[0], 0.15)
        raw_pps = pkt_count / span
        dominant_proto = max(proto_counts.items(), key=lambda kv: kv[1])[0]
        avg_len = total_len / max(len(pkts), 1)
        bg_g = copy.deepcopy(random.choice(self.normal_bg_graphs))

        # 1. Novel Kali UDP Flood / Amplification (hping3 --udp ...)
        if dominant_proto == "udp":
            g_udp = build_novel_attack_graph(
                bg_graph=bg_g,
                profile="udp_amp",
                label_id=4,
                attacker_ip=top_src_ip,
                raw_pps=raw_pps,
                seed=None,
            )
            return g_udp, top_src_ip, pkt_count, f"Kali UDP Flood/Amp ({ int(avg_len) }B)"

        # 2. Novel Kali TCP Xmas / Abnormal Flags / Payload Exploit (hping3 -F -P -U ... or payload exploit)
        if abnormal_tcp_cnt >= max(3, int(len(pkts) * 0.25)):
            g_xmas = build_novel_attack_graph(
                bg_graph=bg_g,
                profile="xmas_stealth",
                label_id=4,
                attacker_ip=top_src_ip,
                raw_pps=raw_pps,
                seed=None,
            )
            return g_xmas, top_src_ip, pkt_count, "Kali TCP Xmas/Stealth Exploit"

        # 3. Classic Kali TCP SYN / ICMP Flood -> Hybrid Fan-In Graph
        bg_ips = list(getattr(bg_g, "ip_list", [f"192.168.{CLIENT_ID}0.{i+10}" for i in range(bg_g.x.size(0))]))
        bg_ei = bg_g.edge_index.cpu().numpy()
        bg_ea = bg_g.edge_attr.cpu().numpy()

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

        proto_str = src_pkts[0][1]
        proto_val = self.encode_proto(proto_str)
        state_val = float(src_pkts[0][3])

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

        bot_nodes = [atk_node_idx]
        ip_prefix = ".".join(top_src_ip.split(".")[:3]) if "." in top_src_ip else "192.168.56"
        for b_off in (1, 2):
            peer_ip = (
                f"{ip_prefix}.{((int(top_src_ip.split('.')[-1]) + b_off) % 240) + 10}"
                if "." in top_src_ip and top_src_ip.split(".")[-1].isdigit()
                else f"192.168.56.{220 + b_off}"
            )
            if peer_ip not in bg_ips:
                bg_ips.append(peer_ip)
            bot_nodes.append(bg_ips.index(peer_ip))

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
            novel_profile="syn_ddos",
            ip_list=bg_ips,
        )
        return hybrid_graph, top_src_ip, pkt_count, "Kali TCP SYN Flood"

    def analyze_graph_and_record(
        self,
        g: Data,
        source_label: str,
        suspect_ip: Optional[str] = None,
        burst_pkts: int = 0,
    ) -> Dict[str, Any]:
        """
        100% Objective SOC Anomaly & Open-Set Detection (ZERO ground-truth cheating!):
        Combines BotnetGAT Softmax/Entropy/Margin with unsupervised Graph Topology & Z-score Forensics.
        """
        pred = predict_graph(self.model, g, device="cpu", class_names=self.class_names)
        forensics = inspect_graph_forensics(g)

        pred_idx = pred["pred_idx"]
        pred_cls = pred["predicted_class"]
        conf = pred["confidence"]
        entropy_norm = pred["entropy_norm"]
        margin_pct = pred["margin_pct"]
        topo_code = forensics["topology_code"]

        is_zero_day_anomaly = False
        anomaly_type = "NONE"
        soc_recommendation = ""
        anomaly_reason = ""
        suggested_mode = "existing"
        suggested_class_id = pred_idx
        suggested_new_name = ""

        # Check 1: Novel Out-of-Distribution (OOD) Protocol / Flag / Asymmetric Signature
        is_novel_udp_sig = topo_code == "novel_udp_amplification"
        is_novel_xmas_sig = topo_code == "novel_xmas_stealth"

        if is_novel_udp_sig or is_novel_xmas_sig:
            expected_prof = "udp_amp" if is_novel_udp_sig else "xmas_stealth"
            # Check if the predicted class is ALREADY a learned custom class matching this profile
            matched_learned_custom = (
                pred_idx >= 4
                and self.custom_class_profiles.get(pred_idx) == expected_prof
                and conf >= 0.60
            )
            if not matched_learned_custom:
                is_zero_day_anomaly = True
                anomaly_type = "OPEN_SET_NOVEL"
                suggested_mode = "new_class"
                suggested_class_id = len(self.class_names)
                suggested_new_name = "UDP_Amplification" if is_novel_udp_sig else "Xmas_Stealth_Attack"
                anomaly_reason = (
                    f"PHÁT HIỆN KIỂU TẤN CÔNG LẠ CHƯA ĐỊNH DANH (OPEN-SET ZERO-DAY): "
                    f"Đặc trưng luồng vượt ngưỡng chuẩn 4 lớp gốc ({forensics['topology_pattern']}, "
                    f"drate_z={forensics['mean_top_drate_z']}, state_z={forensics['max_state_z']}, Entropy={entropy_norm}). "
                    f"Model {self.model_version} đang tạm ép vào '{pred_cls}' ({pred['confidence_pct']}%)."
                )
                soc_recommendation = (
                    f"Bước tiếp theo chuẩn SOC: (1) Cô lập IP nghi vấn bằng iptables -> (2) Chạy Local XAI kiểm tra Subgraph -> "
                    f"(3) Chọn '+ Tạo Lớp Mới (y={len(self.class_names)})' (gợi ý: '{suggested_new_name}') để mở rộng mô hình!"
                )

        # Check 2: Topological Mismatch — Multi-Source Fan-In (>= 3 sources -> 1 victim) vs non-DDoS prediction
        if (not is_zero_day_anomaly) and topo_code == "multi_source_fan_in" and pred_cls != "DDoS" and pred_idx < 4:
            is_zero_day_anomaly = True
            anomaly_type = "TOPOLOGY_MISMATCH"
            suggested_mode = "existing"
            suggested_class_id = 1  # DDoS slot in CLASS_NAMES
            anomaly_reason = (
                f"CẢNH BÁO MÂU THUẪN HÌNH THÁI ĐỒ THỊ (NGHI VẤN ZERO-DAY): "
                f"Quan sát thấy cấu trúc Hội tụ Đa nguồn ({forensics['fan_in_sources']} IP nguồn -> 1 đích, "
                f"srate_z={forensics['mean_top_srate_z']}, conn_dst_z={forensics['mean_top_conn_dst_z']}), "
                f"nhưng Model {self.model_version} lại dự đoán là '{pred_cls}' ({pred['confidence_pct']}%)."
            )
            soc_recommendation = (
                "Bước tiếp theo chuẩn SOC: Chạy Local XAI để xác minh cấu trúc nhiều nút nguồn tô đỏ hội tụ vào Gateway -> "
                "Sau đó chọn nhãn 'y=1: DDoS' tại mục Gán nhãn Chuyên gia & Fine-tune!"
            )

        # Check 3: High Softmax Uncertainty / Ambiguity on Non-Normal Traffic
        if (
            not is_zero_day_anomaly
            and topo_code != "normal_mesh"
            and (entropy_norm > 0.55 or conf < 0.56)
        ):
            is_zero_day_anomaly = True
            anomaly_type = "HIGH_UNCERTAINTY"
            suggested_mode = "new_class"
            suggested_class_id = len(self.class_names)
            suggested_new_name = "Custom_ZeroDay_Attack"
            anomaly_reason = (
                f"CẢNH BÁO ĐỘ BẤT ĐỊNH CAO (UNCERTAIN ANOMALY): Lưu lượng khác thường ({forensics['topology_pattern']}) "
                f"với Entropy={entropy_norm} (biên độ Top1-Top2 chỉ {margin_pct}%). Cần chuyên gia điều tra XAI!"
            )
            soc_recommendation = (
                "Hãy chạy Local XAI xem cấu trúc cạnh quan trọng, sau đó gán vào lớp có sẵn hoặc tạo lớp mới."
            )

        if not is_zero_day_anomaly and pred_cls != "Normal":
            anomaly_reason = (
                f"Nhận diện khớp chữ ký học sâu trên Model {self.model_version}: "
                f"Tấn công '{pred_cls}' (y={pred_idx}) với độ tin cậy {pred['confidence_pct']}% (Entropy thấp={entropy_norm})."
            )

        display_class = (
            f"UNKNOWN ZERO-DAY (ép tạm: {pred_cls})"
            if anomaly_type == "OPEN_SET_NOVEL"
            else pred_cls
        )

        if suspect_ip:
            existing_status = self.suspect_ips.get(suspect_ip, {}).get("status", "SUSPECT")
            self.suspect_ips[suspect_ip] = {
                "ip": suspect_ip,
                "status": existing_status,
                "packets": self.suspect_ips.get(suspect_ip, {}).get("packets", 0) + max(burst_pkts, 18),
                "last_seen": datetime.now().strftime("%H:%M:%S"),
                "predicted_as": display_class,
                "source": source_label,
            }

        self.last_captured_graph = g
        self.last_capture_source = source_label
        self.last_detection = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": source_label,
            "model_version": self.model_version,
            "pred_idx": pred_idx,
            "predicted_class": pred_cls,
            "display_class": display_class,
            "confidence": conf,
            "confidence_pct": pred["confidence_pct"],
            "entropy_norm": entropy_norm,
            "margin_pct": margin_pct,
            "energy_score": pred["energy_score"],
            "probabilities": pred["probabilities"],
            "forensics": forensics,
            "is_zero_day_anomaly": is_zero_day_anomaly,
            "anomaly_type": anomaly_type,
            "is_attack": pred_cls != "Normal" or is_zero_day_anomaly,
            "anomaly_reason": anomaly_reason,
            "soc_recommendation": soc_recommendation,
            "suggested_mode": suggested_mode,
            "suggested_class_id": suggested_class_id,
            "suggested_new_name": suggested_new_name,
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
            "class_names": self.class_names,
            "num_classes": len(self.class_names),
            "custom_class_profiles": {str(k): v for k, v in self.custom_class_profiles.items()},
            "dataset_loaded": self.dataset_loaded,
            "dataset_summary": self.dataset_summary,
            "eval_before": self.eval_before,
            "eval_after": self.eval_after,
            "training_state": self.training_state,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "epoch_history": self.epoch_history,
            "has_new_class": self.has_new_class,
            "last_trained_class_id": self.last_trained_class_id,
            "last_trained_class_name": self.last_trained_class_name,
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
        "num_classes": len(runtime.class_names),
        "class_names": runtime.class_names,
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
                payload_len = 60
                try:
                    conn.settimeout(0.02)
                    chunk = conn.recv(1024)
                    if chunk:
                        payload_len = 54 + len(chunk)
                except Exception:
                    pass
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if (not runtime.scapy_active) or src_ip.startswith("127."):
                    st_num = 8 if payload_len > 150 else 3
                    runtime.record_packet(
                        src_ip,
                        "tcp",
                        payload_len,
                        state_num=st_num,
                        tcp_flags=0x18 if payload_len > 150 else 0x02,
                        from_forwarded_socket=True,
                    )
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
                data, addr = usock.recvfrom(4096)
                if (not runtime.scapy_active) or addr[0].startswith("127."):
                    runtime.record_packet(
                        addr[0],
                        "udp",
                        len(data),
                        state_num=4,
                        tcp_flags=0,
                        from_forwarded_socket=True,
                    )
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
                if int(pkt[TCP].sport) == ATTACK_PORT:
                    return
                flags = int(pkt[TCP].flags)
                if (flags & 0x20) or (flags & 0x01) or flags == 0 or pkt_len > 150:
                    st_num = 8
                elif flags & 0x02:
                    st_num = 3
                else:
                    st_num = 1
                runtime.record_packet(src_ip, "tcp", pkt_len, state_num=st_num, tcp_flags=flags)
            elif UDP in pkt:
                if int(pkt[UDP].sport) == ATTACK_PORT:
                    return
                runtime.record_packet(src_ip, "udp", pkt_len, state_num=4, tcp_flags=0)
            elif ICMP in pkt:
                runtime.record_packet(src_ip, "icmp", pkt_len, state_num=2, tcp_flags=0)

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
        runtime.class_names,
    )

    det_info = detection or runtime.last_detection or {}
    reported_cls = (
        "UNKNOWN_ZERO_DAY"
        if det_info.get("anomaly_type") == "OPEN_SET_NOVEL"
        else xai_out["prediction"]["predicted_class"]
    )

    alert_payload = {
        "client_id": CLIENT_ID,
        "domain": f"{DOMAIN_NAME} (Domain {CLIENT_ID})",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model_version": runtime.model_version,
        "predicted_class": reported_cls,
        "raw_predicted_class": xai_out["prediction"]["predicted_class"],
        "confidence": xai_out["prediction"]["confidence"],
        "entropy_norm": xai_out["prediction"]["entropy_norm"],
        "is_anomaly": bool(det_info.get("is_zero_day_anomaly", reported_cls != "Normal")),
        "anomaly_type": det_info.get("anomaly_type", "NONE"),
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

        if len(batch) >= 8:
            if not (runtime.model_loaded and runtime.dataset_loaded):
                runtime.add_log(
                    f"Phát hiện {len(batch)} gói tin trên cổng {ATTACK_PORT}! Hãy bấm nạp Model & Đồ thị miền để phân tích GAT."
                )
                await ws_manager.broadcast({"type": "sniffer_tick", "state": runtime.snapshot()})
                continue

            hybrid_g, attacker_ip, pkt_cnt, attack_desc = runtime.build_hybrid_graph_from_packets(batch)
            det = runtime.analyze_graph_and_record(
                hybrid_g,
                source_label=f"{attack_desc} ({attacker_ip}:{ATTACK_PORT}, {pkt_cnt} pkts)",
                suspect_ip=attacker_ip,
                burst_pkts=pkt_cnt,
            )
            runtime.add_log(
                f"[LIVE SNIFFER] {attack_desc} từ {attacker_ip} ({pkt_cnt} gói) -> Kết quả: {det['display_class']} ({det['confidence_pct']}% | Entropy={det['entropy_norm']})."
            )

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


def _apply_server_headers_and_state_dict(
    loaded_sd: Dict[str, torch.Tensor],
    ver: str,
    names_header: Optional[str] = None,
    profiles_header: Optional[str] = None,
) -> None:
    target_k = infer_num_classes_from_state_dict(loaded_sd)
    parsed_names: Optional[List[str]] = None
    if names_header:
        try:
            parsed_names = json.loads(names_header)
        except Exception:
            parsed_names = None

    if profiles_header:
        try:
            prof_dict = json.loads(profiles_header)
            for k_str, prof_val in prof_dict.items():
                runtime.custom_class_profiles[int(k_str)] = str(prof_val)
        except Exception:
            pass

    expand_model_classes(runtime.model, target_k)
    runtime.model.load_state_dict(loaded_sd, strict=True)
    runtime.model.eval()
    runtime.class_names = normalize_class_names(parsed_names or runtime.class_names, min_len=target_k)[:target_k]
    runtime.model_loaded = True
    runtime.model_version = ver


@app.post("/api/init_model")
async def init_model_from_server(payload: Optional[Dict[str, Any]] = None):
    """Download Global Model (.pth) + dynamic class metadata from Cloud FL Server and initialize BotnetGAT."""
    loaded_sd = None
    ver = (payload or {}).get("version", "v1")
    names_hdr = None
    profiles_hdr = None

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(f"{SERVER_URL}/api/global_model")
            if resp.status_code == 200:
                ver = resp.headers.get("X-Model-Version", ver)
                names_hdr = resp.headers.get("X-Class-Names")
                profiles_hdr = resp.headers.get("X-Custom-Profiles")
                loaded_sd = torch.load(io.BytesIO(resp.content), map_location="cpu", weights_only=True)
    except Exception:
        pass

    if loaded_sd is None:
        fallback_p = DATA_DIR / "global_model_v1.pth"
        if not fallback_p.exists():
            raise HTTPException(status_code=500, detail="Không thể tải Global Model từ Server hoặc ổ đĩa cục bộ.")
        loaded_sd = load_model_state(str(fallback_p), device="cpu")
        ver = "v1"
        names_hdr = json.dumps(CLASS_NAMES)

    _apply_server_headers_and_state_dict(loaded_sd, ver, names_hdr, profiles_hdr)

    if runtime.dataset_loaded:
        runtime.eval_before = evaluate_four_classes(
            runtime.model, runtime.get_eval_suite(), device="cpu", class_names=runtime.class_names
        )

    runtime.add_log(
        f"Đã nhận & khởi tạo Global Model {ver} ({len(runtime.class_names)} lớp: {', '.join(runtime.class_names)}) từ Cloud FL Server."
    )
    await push_telemetry_to_server(f"Đã nạp Global Model {ver} ({len(runtime.class_names)} lớp)")
    await ws_manager.broadcast({"type": "state_update", "state": runtime.snapshot()})
    return {
        "status": "ok",
        "model_version": runtime.model_version,
        "class_names": runtime.class_names,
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

    train_cls_counts = {cname: 0 for cname in runtime.class_names}
    test_cls_counts = {cname: 0 for cname in runtime.class_names}
    for g in runtime.train_graphs:
        idx = int(g.y.item())
        if idx < len(runtime.class_names):
            train_cls_counts[runtime.class_names[idx]] += 1
    for g in runtime.test_graphs:
        idx = int(g.y.item())
        if idx < len(runtime.class_names):
            test_cls_counts[runtime.class_names[idx]] += 1

    runtime.dataset_summary = {
        "total_graphs": len(all_graphs),
        "train_total": len(runtime.train_graphs),
        "test_total": len(runtime.test_graphs),
        "train_by_class": train_cls_counts,
        "test_by_class": test_cls_counts,
        "newly_labeled_by_class": {},
        "local_path": f"/app/data/client_{CLIENT_ID}_graphs.pt",
    }
    runtime.dataset_loaded = True

    if runtime.model_loaded:
        runtime.eval_before = evaluate_four_classes(
            runtime.model, runtime.get_eval_suite(), device="cpu", class_names=runtime.class_names
        )

    runtime.add_log(
        f"Đã nạp dữ liệu đồ thị cục bộ của miền {DOMAIN_NAME}: {len(runtime.train_graphs)} Train / {len(runtime.test_graphs)} Test (Lớp DDoS & các lớp Zero-Day mới = 0)."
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
    """
    Backup Demo Controls:
      - normal: Normal IoT traffic
      - ddos: Pre-allocated Zero-Day DDoS (from ddos_attack_samples.pt)
      - dos: Single-source DoS attack
      - udp_amp: Brand-new 5th+ attack type (UDP Payload Amplification Flood)
      - xmas_stealth: Brand-new 5th/6th+ attack type (TCP Xmas Flag / Lateral Stealth Exploit)
    """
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
            g, source_label="Demo Control: Lưu lượng IoT Normal"
        )
    elif stype == "ddos":
        offset = 0 if CLIENT_ID == "1" else 10
        idx = offset + (runtime.sim_cursors["ddos"] % 10)
        runtime.sim_cursors["ddos"] += 1
        g = copy.deepcopy(runtime.ddos_samples[idx % len(runtime.ddos_samples)])

        ei = g.edge_index.cpu().numpy()
        vals, counts = np.unique(ei[0], return_counts=True)
        top_u = int(vals[counts.argmax()])
        ip_list = list(getattr(g, "ip_list", [f"192.168.10.{i+2}" for i in range(g.x.size(0))]))
        sim_attacker_ip = f"192.168.56.{105 + int(CLIENT_ID)}"
        ip_list[top_u] = sim_attacker_ip
        g.ip_list = ip_list
        g.novel_profile = "syn_ddos"

        det = runtime.analyze_graph_and_record(
            g,
            source_label="Mẫu DDoS thực tế (ddos_attack_samples.pt)",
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
            source_label="Demo Control: Tấn công DoS đơn nguồn",
            suspect_ip=suspect,
            burst_pkts=42,
        )
    elif stype in ("udp_amp", "novel_udp"):
        cur = runtime.sim_cursors["udp_amp"]
        runtime.sim_cursors["udp_amp"] += 1
        bg_g = copy.deepcopy(runtime.normal_bg_graphs[cur % len(runtime.normal_bg_graphs)])
        sim_ip = f"192.168.56.{210 + int(CLIENT_ID)}"
        g = build_novel_attack_graph(
            bg_graph=bg_g,
            profile="udp_amp",
            label_id=4,
            attacker_ip=sim_ip,
            raw_pps=320.0,
            seed=7000 + int(CLIENT_ID) * 50 + cur,
        )
        det = runtime.analyze_graph_and_record(
            g,
            source_label="Tấn công Kiểu Mới: Kali UDP Payload Amplification (600B Flood)",
            suspect_ip=sim_ip,
            burst_pkts=96,
        )
    elif stype in ("xmas_stealth", "novel_xmas"):
        cur = runtime.sim_cursors["xmas_stealth"]
        runtime.sim_cursors["xmas_stealth"] += 1
        bg_g = copy.deepcopy(runtime.normal_bg_graphs[cur % len(runtime.normal_bg_graphs)])
        sim_ip = f"192.168.56.{230 + int(CLIENT_ID)}"
        g = build_novel_attack_graph(
            bg_graph=bg_g,
            profile="xmas_stealth",
            label_id=4,
            attacker_ip=sim_ip,
            raw_pps=140.0,
            seed=8000 + int(CLIENT_ID) * 50 + cur,
        )
        det = runtime.analyze_graph_and_record(
            g,
            source_label="Tấn công Kiểu Mới: Kali TCP Xmas Flag (FIN+PSH+URG) Stealth Exploit",
            suspect_ip=sim_ip,
            burst_pkts=64,
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="sim_type phải thuộc: normal, ddos, dos, udp_amp, xmas_stealth",
        )

    runtime.add_log(
        f"[{det['source']}] Kết quả ({runtime.model_version}): {det['display_class']} ({det['confidence_pct']}% | Entropy={det['entropy_norm']})."
    )
    if stype != "normal":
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


def _infer_captured_profile(g: Data) -> str:
    explicit = getattr(g, "novel_profile", None)
    if explicit in ("udp_amp", "xmas_stealth"):
        return str(explicit)
    forensics = inspect_graph_forensics(g)
    if forensics["topology_code"] == "novel_udp_amplification":
        return "udp_amp"
    if forensics["topology_code"] == "novel_xmas_stealth":
        return "xmas_stealth"
    return "custom_generic"


def _model_already_knows_ddos() -> bool:
    """Check if current loaded model already recognizes DDoS (e.g., from an earlier round or Hot-Reload v2)."""
    if not runtime.ddos_samples:
        return False
    res = evaluate_four_classes(
        runtime.model, runtime.ddos_samples[:6], device="cpu", class_names=runtime.class_names
    )
    return float(res["per_class_acc"].get("DDoS", 0.0)) >= 50.0


def _prepare_local_finetune_set(target_label: int, novel_profile: str) -> List[Data]:
    """
    Construct a balanced Class-Incremental local training mix strictly inside the Edge Pod:
      - Newly labeled incident graphs (y = target_label, whether y=1 DDoS or dynamic new class y=4, 5...)
      - Experience Replay of Normal (0), DoS (2), Reconnaissance (3), plus any previously learned classes!
    """
    captured = _strip_graph_tensors(runtime.last_captured_graph, y_override=target_label)
    target_mix: List[Data] = []

    if target_label == 1:
        for _ in range(20):
            g_aug = copy.deepcopy(captured)
            g_aug.edge_attr = g_aug.edge_attr + torch.randn_like(g_aug.edge_attr) * 0.06
            g_aug.x = g_aug.x + torch.randn_like(g_aug.x) * 0.03
            target_mix.append(g_aug)
        # Strictly use first half of DDoS templates (indices 0..9) for training; indices 10..19 held out for eval
        for g_sample in runtime.ddos_samples[:10]:
            for _ in range(4):
                g_s = _strip_graph_tensors(g_sample, y_override=1)
                g_s.edge_attr = g_s.edge_attr + torch.randn_like(g_s.edge_attr) * 0.04
                target_mix.append(g_s)
    elif target_label >= 4:
        for _ in range(26):
            g_aug = copy.deepcopy(captured)
            g_aug.edge_attr = g_aug.edge_attr + torch.randn_like(g_aug.edge_attr) * 0.07
            g_aug.x = g_aug.x + torch.randn_like(g_aug.x) * 0.03
            target_mix.append(g_aug)
        # Augment on diverse local Normal background IoT graphs (seeds 1000.. strictly disjoint from eval seeds 9000..)
        for i in range(34):
            bg_g = runtime.normal_bg_graphs[i % len(runtime.normal_bg_graphs)]
            g_syn = build_novel_attack_graph(
                bg_graph=bg_g,
                profile=novel_profile,
                label_id=target_label,
                attacker_ip=f"192.168.56.{120 + (i % 40)}",
                raw_pps=random.uniform(120.0, 380.0),
                seed=1000 + target_label * 100 + i,
            )
            target_mix.append(_strip_graph_tensors(g_syn, y_override=target_label))
    else:
        for _ in range(32):
            g_aug = copy.deepcopy(captured)
            g_aug.edge_attr = g_aug.edge_attr + torch.randn_like(g_aug.edge_attr) * 0.05
            target_mix.append(g_aug)

    # Save prototypes in local memory bank for future multi-round continual learning
    if target_label == 1 or target_label >= 4:
        runtime.learned_class_bank[target_label] = copy.deepcopy(target_mix[:52])

    replay_graphs: List[Data] = []
    for cls_id, take_n in [(0, 55), (2, 65), (3, 50)]:
        cls_pool = [g for g in runtime.train_graphs if int(g.y.item()) == cls_id]
        chosen = random.sample(cls_pool, min(take_n, len(cls_pool)))
        for g_old in chosen:
            replay_graphs.append(_strip_graph_tensors(g_old))

    # Replay DDoS (y=1) at full balanced strength if we are now training a 5th+ class AND DDoS was already learned!
    if target_label != 1 and (1 in runtime.learned_class_bank or _model_already_knows_ddos()):
        if 1 in runtime.learned_class_bank:
            replay_graphs.extend(copy.deepcopy(runtime.learned_class_bank[1][:52]))
        else:
            for g_sample in runtime.ddos_samples[:10]:
                for _ in range(5):
                    g_s = _strip_graph_tensors(g_sample, y_override=1)
                    g_s.edge_attr = g_s.edge_attr + torch.randn_like(g_s.edge_attr) * 0.04
                    replay_graphs.append(g_s)

    # Replay any previously learned custom classes (e.g., learning Class #6 after Class #5)
    for prev_cls, bank_list in runtime.learned_class_bank.items():
        if prev_cls >= 4 and prev_cls != target_label:
            replay_graphs.extend(copy.deepcopy(bank_list[:48]))

    combined = target_mix + replay_graphs
    random.shuffle(combined)
    return combined


def _train_one_epoch_sync(
    model: BotnetGAT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    target_label: int,
    absent_classes: List[int],
) -> Tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    target_correct = 0
    target_total = 0

    out_head: nn.Linear = model.classifier[4]  # type: ignore[assignment]

    for batch in loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()

        # Federated Class-Incremental Gradient Control:
        # 1. Zero gradients of absent classes (0 local samples) so unlearned/other-domain classes never drift negative.
        # 2. When expanding a new class (target_label >= 4), gently scale gradients on already-converged head rows (0..target_label-1)
        #    so the new class row learns rapidly while preserving existing DDoS/DoS/Recon boundaries intact!
        if out_head.weight.grad is not None and out_head.bias.grad is not None:
            if target_label >= 4:
                out_head.weight.grad[:target_label].mul_(0.20)
                out_head.bias.grad[:target_label].mul_(0.20)
            for c_abs in absent_classes:
                if 0 <= c_abs < out_head.out_features:
                    out_head.weight.grad[c_abs].zero_()
                    out_head.bias.grad[c_abs].zero_()

        optimizer.step()

        preds = out.argmax(dim=-1)
        total_loss += float(loss.item()) * batch.num_graphs
        total_correct += int((preds == batch.y).sum().item())
        total_count += int(batch.num_graphs)

        t_mask = batch.y == target_label
        if t_mask.sum() > 0:
            target_total += int(t_mask.sum().item())
            target_correct += int((preds[t_mask] == target_label).sum().item())

    avg_loss = total_loss / max(total_count, 1)
    train_acc = (total_correct / max(total_count, 1)) * 100.0
    target_acc = (target_correct / max(target_total, 1)) * 100.0
    return round(avg_loss, 4), round(train_acc, 2), round(target_acc, 2)


@app.post("/api/local_train")
async def run_local_finetune(payload: Optional[Dict[str, Any]] = None):
    """
    Human-in-the-Loop Labeling + Class-Incremental Local Fine-tuning (6 Epochs on Edge CPU):
      - Supports selecting an existing class (0..K-1, e.g., y=1 DDoS)
      - OR dynamically registering a brand-new 5th, 6th... class (expanding BotnetGAT.classifier[4] -> K+1)!
    """
    if not (runtime.model_loaded and runtime.dataset_loaded):
        raise HTTPException(status_code=400, detail="Vui lòng nạp Model và Đồ thị miền trước khi huấn luyện!")
    if runtime.last_captured_graph is None:
        raise HTTPException(
            status_code=400,
            detail="Chưa có mẫu đồ thị nào được bắt! Hãy bắn tấn công từ Kali hoặc bấm nút Giả lập trước.",
        )
    if runtime.training_state == "TRAINING":
        raise HTTPException(status_code=409, detail="Quá trình huấn luyện cục bộ đang diễn ra!")

    req = payload or {}
    label_mode = str(req.get("label_mode", "existing")).strip().lower()
    novel_prof = _infer_captured_profile(runtime.last_captured_graph)
    expanded_new_slot = False

    if label_mode == "new_class":
        raw_name = str(req.get("new_class_name", "")).strip()
        clean_name = re.sub(r"[^a-zA-Z0-9_\-\sÀ-ỹ]", "", raw_name).strip().replace(" ", "_")[:32]
        if not clean_name:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng nhập tên cho Lớp tấn công mới (ví dụ: UDP_Amplification hoặc Xmas_Stealth)!",
            )
        # Reuse index if name already exists, else allocate new class index K
        existing_lower = {c.lower(): idx for idx, c in enumerate(runtime.class_names)}
        if clean_name.lower() in existing_lower:
            target_label = existing_lower[clean_name.lower()]
            target_name = runtime.class_names[target_label]
        else:
            target_label = len(runtime.class_names)
            target_name = clean_name
            expanded_new_slot = True
    else:
        target_label = int(req.get("target_class_id", 1))
        if target_label < 0 or target_label >= len(runtime.class_names):
            raise HTTPException(status_code=400, detail=f"Chỉ số nhãn y={target_label} không hợp lệ.")
        target_name = runtime.class_names[target_label]

    runtime.training_state = "TRAINING"
    runtime.total_epochs = 6
    runtime.current_epoch = 0
    runtime.epoch_history = []

    planned_names = list(runtime.class_names) + ([target_name] if expanded_new_slot else [])
    extra_prof = (target_label, novel_prof) if (target_label >= 4) else None
    eval_suite = runtime.get_eval_suite(extra_class_profile=extra_prof)

    # Evaluate BEFORE expanding/training so new class genuinely records 0.0% baseline accuracy!
    runtime.eval_before = await asyncio.to_thread(
        evaluate_four_classes, runtime.model, eval_suite, "cpu", planned_names
    )

    if expanded_new_slot:
        runtime.class_names.append(target_name)
        runtime.custom_class_profiles[target_label] = novel_prof
        expand_model_classes(runtime.model, len(runtime.class_names))
        runtime.add_log(
            f"[DYNAMIC HEAD EXPANSION] Đã mở rộng tầng phân loại BotnetGAT lên {len(runtime.class_names)} lớp: gán y={target_label} -> '{target_name}' (profile={novel_prof})."
        )
    elif target_label >= 4 and target_label not in runtime.custom_class_profiles:
        runtime.custom_class_profiles[target_label] = novel_prof

    finetune_set = _prepare_local_finetune_set(target_label=target_label, novel_profile=novel_prof)
    loader = DataLoader(finetune_set, batch_size=16, shuffle=True)

    num_total_cls = len(runtime.class_names)
    present_cls = {int(g.y.item()) for g in finetune_set}
    absent_cls = [c for c in range(num_total_cls) if c not in present_cls]

    if target_label == 1 and runtime.model_version == "v1":
        with torch.no_grad():
            runtime.model.classifier[-1].bias.data[1].zero_()

    head_params = list(runtime.model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in runtime.model.parameters() if id(p) not in head_ids]
    bb_lr = 0.0006 if target_label >= 4 else 0.0020
    hd_lr = 0.0110 if target_label >= 4 else 0.0085
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": bb_lr},
            {"params": head_params, "lr": hd_lr},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=runtime.total_epochs, eta_min=2e-4)

    cls_weights = [1.0] * num_total_cls
    if 1 in present_cls:
        cls_weights[1] = 1.45
    if 2 < num_total_cls:
        cls_weights[2] = 1.22
    cls_weights[target_label] = 1.45
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float), label_smoothing=0.04)

    newly_map = runtime.dataset_summary.setdefault("newly_labeled_by_class", {})
    newly_map[target_name] = int(newly_map.get(target_name, 0)) + 64
    runtime.dataset_summary["train_by_class"].setdefault(target_name, 0)

    runtime.add_log(
        f"Bắt đầu Fine-tune cục bộ 6 Epoch cho nhãn y={target_label} ('{target_name}') tại Pod {runtime.telemetry['pod_hostname']} (CPU {runtime.telemetry['cpu_limit']})."
    )
    await push_telemetry_to_server(
        f"Đang Local Fine-tune nhãn y={target_label} ('{target_name}', tổng {num_total_cls} lớp tại Edge CPU)"
    )
    await ws_manager.broadcast({"type": "train_started", "state": runtime.snapshot()})

    t_start = time.perf_counter()
    for ep in range(1, runtime.total_epochs + 1):
        ep_t0 = time.perf_counter()
        loss_val, acc_val, target_acc = await asyncio.to_thread(
            _train_one_epoch_sync,
            runtime.model,
            loader,
            optimizer,
            criterion,
            target_label,
            absent_cls,
        )
        scheduler.step()
        ep_elapsed = time.perf_counter() - ep_t0
        if ep_elapsed < 0.85:
            await asyncio.sleep(0.85 - ep_elapsed)

        runtime.current_epoch = ep
        tel = read_pod_telemetry()
        ep_record = {
            "epoch": ep,
            "loss": loss_val,
            "train_acc": acc_val,
            "ddos_acc": target_acc,
            "target_acc": target_acc,
            "target_class_name": target_name,
            "target_class_id": target_label,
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

    eval_suite_final = runtime.get_eval_suite()
    runtime.eval_after = await asyncio.to_thread(
        evaluate_four_classes, runtime.model, eval_suite_final, "cpu", runtime.class_names
    )
    runtime.training_state = "COMPLETED"
    runtime.has_new_class = target_label == 1 or target_label >= 4
    runtime.last_trained_class_id = target_label
    runtime.last_trained_class_name = target_name
    runtime.weights_sent = False
    base_ver = runtime.model_version.split("+")[0]
    runtime.model_version = f"{base_ver}+local({num_total_cls}cls)"

    # Re-evaluate the captured attack graph immediately to demonstrate instant recognition of the newly taught class
    runtime.analyze_graph_and_record(
        runtime.last_captured_graph,
        source_label=f"{runtime.last_capture_source} (Kiểm tra lại sau khi học '{target_name}')",
    )

    learned_cls_acc = runtime.eval_after["per_class_acc"].get(target_name, 0.0)
    runtime.add_log(
        f"Hoàn tất Local Fine-tune tại Pod {runtime.telemetry['pod_hostname']}! Độ chính xác lớp '{target_name}' (y={target_label}) đạt {learned_cls_acc}% (0 Byte dữ liệu thô rời Pod)."
    )
    await push_telemetry_to_server(
        f"Hoàn tất Fine-tune lớp '{target_name}' (y={target_label}): Acc = {learned_cls_acc}%"
    )
    await ws_manager.broadcast({
        "type": "train_completed",
        "eval_before": runtime.eval_before,
        "eval_after": runtime.eval_after,
        "state": runtime.snapshot(),
    })
    return {
        "status": "completed",
        "trained_class_id": target_label,
        "trained_class_name": target_name,
        "class_names": runtime.class_names,
        "epoch_history": runtime.epoch_history,
        "eval_before": runtime.eval_before,
        "eval_after": runtime.eval_after,
    }


@app.post("/api/send_weights")
async def send_weights_to_server():
    """Upload pure tensor state_dict (.pth) + dynamic class schema metadata to Cloud FL Server (0 raw data bytes)."""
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
        "class_names_json": json.dumps(runtime.class_names),
        "custom_profiles_json": json.dumps({str(k): v for k, v in runtime.custom_class_profiles.items()}),
        "trained_class_name": runtime.last_trained_class_name or "",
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
        f"Đã upload ma trận trọng số ({round(len(weight_bytes)/1024, 1)} KB | {len(runtime.class_names)} lớp: {', '.join(runtime.class_names)}) lên Cloud Server."
    )
    await ws_manager.broadcast({"type": "weights_sent", "state": runtime.snapshot()})
    return res_json


@app.post("/api/reload_model")
async def reload_global_model(payload: Optional[Dict[str, Any]] = None):
    """Hot-reload newly aggregated Global Model (including any dynamically expanded 5th+ classes) from Cloud Server."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{SERVER_URL}/api/global_model")
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Không tải được Global Model mới từ Server.")
        new_ver = resp.headers.get("X-Model-Version") or (payload or {}).get("version", "v2")
        names_hdr = resp.headers.get("X-Class-Names")
        profiles_hdr = resp.headers.get("X-Custom-Profiles")
        new_sd = torch.load(io.BytesIO(resp.content), map_location="cpu", weights_only=True)

    # Parse incoming class names first so eval_before on Client 2 also shows 0% baseline on any newly received 5th+ class!
    incoming_k = infer_num_classes_from_state_dict(new_sd)
    incoming_names = runtime.class_names
    if names_hdr:
        try:
            incoming_names = normalize_class_names(json.loads(names_hdr), min_len=incoming_k)[:incoming_k]
        except Exception:
            pass
    if profiles_hdr:
        try:
            for k_s, p_v in json.loads(profiles_hdr).items():
                runtime.custom_class_profiles[int(k_s)] = str(p_v)
        except Exception:
            pass

    if runtime.dataset_loaded and (runtime.eval_before is None or incoming_k > get_model_num_classes(runtime.model)):
        runtime.eval_before = await asyncio.to_thread(
            evaluate_four_classes,
            runtime.model,
            runtime.get_eval_suite(),
            "cpu",
            incoming_names,
        )

    _apply_server_headers_and_state_dict(new_sd, new_ver, names_hdr, profiles_hdr)
    runtime.has_new_class = False
    runtime.training_state = "IDLE"

    if runtime.dataset_loaded:
        for cname in runtime.class_names:
            runtime.dataset_summary.setdefault("train_by_class", {}).setdefault(cname, 0)
        runtime.eval_after = await asyncio.to_thread(
            evaluate_four_classes,
            runtime.model,
            runtime.get_eval_suite(),
            "cpu",
            runtime.class_names,
        )

    runtime.add_log(
        f"[HOT-RELOAD] Đã nạp nóng Global Model {new_ver} ({len(runtime.class_names)} lớp: {', '.join(runtime.class_names)}) vào BotnetGAT!"
    )
    await push_telemetry_to_server(f"Đã Hot-Reload Global Model {new_ver} ({len(runtime.class_names)} lớp)")
    await ws_manager.broadcast({
        "type": "model_reloaded",
        "model_version": new_ver,
        "class_names": runtime.class_names,
        "state": runtime.snapshot(),
    })
    return {"status": "reloaded", "model_version": new_ver, "class_names": runtime.class_names}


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
    runtime.last_trained_class_id = None
    runtime.last_trained_class_name = None
    runtime.weights_sent = False
    runtime.eval_after = None
    runtime.last_captured_graph = None
    runtime.last_detection = None
    runtime.last_xai_result = None
    runtime.class_names = list(CLASS_NAMES)
    runtime.custom_class_profiles.clear()
    runtime.learned_class_bank.clear()
    expand_model_classes(runtime.model, len(CLASS_NAMES))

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

    runtime.add_log(f"Đã khôi phục Pod Client {CLIENT_ID} về trạng thái {mode.upper()} (4 lớp mặc định).")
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
