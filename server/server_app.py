import asyncio
import copy
import csv
import io
import json
import os
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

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
    infer_num_classes_from_state_dict,
    load_model_state,
    load_pyg_data,
    normalize_class_names,
    weighted_heterogeneous_fed_avg,
)

torch.set_num_threads(1)

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data")))
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
CLIENT_1_URL = os.getenv("CLIENT_1_URL", "http://client-1-svc:8080")
CLIENT_2_URL = os.getenv("CLIENT_2_URL", "http://client-2-svc:8080")

CLIENT_URLS = {
    "1": CLIENT_1_URL,
    "2": CLIENT_2_URL,
}

app = FastAPI(
    title="Federated GAT + XAI Cloud Coordinator & Class-Incremental SOC Dashboard",
    version="3.0.0",
)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def get_pod_network_info() -> Dict[str, str]:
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
    return {"pod_hostname": hostname, "pod_ip": pod_ip}


def load_cloud_gpu_benchmark(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.exists():
        return {
            "GNNExplainer": {"latency_ms": 2189.72, "fid_plus": 0.572, "fid_minus": 0.186, "sparsity": 72.84},
            "Attention Rollout": {"latency_ms": 4.64, "fid_plus": 0.528, "fid_minus": 0.330, "sparsity": 61.51},
            "rows": 0,
        }
    gnn_lat, gnn_fp, gnn_fm, gnn_sp = [], [], [], []
    att_lat, att_fp, att_fm, att_sp = [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gnn_fp.append(float(row["GNN_Fid+"]))
            gnn_fm.append(float(row["GNN_Fid-"]))
            gnn_sp.append(float(row["GNN_Sparsity(%)"]))
            gnn_lat.append(float(row["GNN_Latency(ms)"]))
            att_fp.append(float(row["Att_Fid+"]))
            att_fm.append(float(row["Att_Fid-"]))
            att_sp.append(float(row["Att_Sparsity(%)"]))
            att_lat.append(float(row["Att_Latency(ms)"]))

    n = max(len(gnn_lat), 1)
    return {
        "GNNExplainer": {
            "latency_ms": round(sum(gnn_lat) / n, 2),
            "fid_plus": round(sum(gnn_fp) / n, 4),
            "fid_minus": round(sum(gnn_fm) / n, 4),
            "sparsity": round(sum(gnn_sp) / n, 2),
        },
        "Attention Rollout": {
            "latency_ms": round(sum(att_lat) / n, 2),
            "fid_plus": round(sum(att_fp) / n, 4),
            "fid_minus": round(sum(att_fm) / n, 4),
            "sparsity": round(sum(att_sp) / n, 2),
        },
        "rows": len(gnn_lat),
    }


class ConnectionManager:
    def __init__(self) -> None:
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        stale: List[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


ws_manager = ConnectionManager()


def default_client_entry(cid: str, default_domain: str) -> Dict[str, Any]:
    return {
        "client_id": cid,
        "domain_name": default_domain,
        "service_url": CLIENT_URLS[cid],
        "pod_hostname": f"client-{cid} (chờ kết nối...)",
        "pod_ip": "N/A",
        "cpu_limit": "500m",
        "mem_limit": "1024 MiB",
        "rss_memory_mb": 0.0,
        "online": False,
        "model_loaded": False,
        "current_model_version": "Chưa nạp",
        "num_classes": 4,
        "class_names": list(CLASS_NAMES),
        "dataset_loaded": False,
        "dataset_summary": {},
        "training_state": "IDLE",
        "current_epoch": 0,
        "total_epochs": 6,
        "last_loss": None,
        "last_acc": None,
        "weights_uploaded": False,
        "has_new_class": False,
        "trained_class_name": "",
        "uploaded_num_classes": 4,
        "upload_time": None,
        "weight_size_kb": 0.0,
        "raw_data_bytes_received": 0,
    }


class CoordinatorState:
    def __init__(self) -> None:
        self.server_pod = get_pod_network_info()
        self.v1_path = DATA_DIR / "global_model_v1.pth"
        self.v2_path = DATA_DIR / "global_model_v2.pth"
        self.active_model_path = self.v1_path
        self.model_version = "v1"
        self.version_num = 1

        self.class_names: List[str] = list(CLASS_NAMES)
        self.custom_class_profiles: Dict[int, str] = {}

        if not self.v1_path.exists():
            raise FileNotFoundError(f"Missing global_model_v1.pth at {self.v1_path}")

        self.v1_state_dict = load_model_state(str(self.v1_path), device="cpu")
        self.v1_ref_model = BotnetGAT(
            node_dim=4,
            edge_dim=len(EDGE_FEATURE_COLS),
            hidden_dim=64,
            heads=4,
            num_classes=len(CLASS_NAMES),
        )
        self.v1_ref_model.load_state_dict(self.v1_state_dict)
        self.v1_ref_model.eval()

        self.global_model = BotnetGAT(
            node_dim=4,
            edge_dim=len(EDGE_FEATURE_COLS),
            hidden_dim=64,
            heads=4,
            num_classes=len(CLASS_NAMES),
        )
        self.current_state_dict = copy.deepcopy(self.v1_state_dict)
        self.global_model.load_state_dict(self.current_state_dict)
        self.global_model.eval()

        self.base_validation_graphs = self._load_base_validation_suite()
        self.normal_val_pool = [g for g in self.base_validation_graphs if int(g.y.item()) == 0]
        val_suite = self.get_validation_suite()
        self.global_eval_v1 = evaluate_four_classes(
            self.v1_ref_model, val_suite, device="cpu", class_names=self.class_names
        )
        self.global_eval_current = copy.deepcopy(self.global_eval_v1)

        self.cloud_benchmark = load_cloud_gpu_benchmark(DATA_DIR / "xai_benchmark_cloud_gpu.csv")
        self.edge_latency_records: Dict[str, List[float]] = {
            "GNNExplainer": [],
            "Attention Rollout": [],
        }

        self.clients: Dict[str, Dict[str, Any]] = {
            "1": default_client_entry("1", "Smart Home"),
            "2": default_client_entry("2", "Smart Factory"),
        }
        self.uploaded_weights: Dict[str, Dict[str, torch.Tensor]] = {}
        self.uploaded_class_names: Dict[str, List[str]] = {}
        self.uploaded_custom_profiles: Dict[str, Dict[int, str]] = {}

        self.alerts: List[Dict[str, Any]] = []
        self.events_log: List[Dict[str, str]] = []
        self.last_aggregation_info: Optional[Dict[str, Any]] = None

        self.add_log(
            f"Cloud FL Coordinator khởi động trên Pod {self.server_pod['pod_hostname']} ({self.server_pod['pod_ip']}). Đã nạp Global Model v1 (4 lớp nền, sẵn sàng mở rộng lớp động)."
        )

    def _load_base_validation_suite(self) -> List[Any]:
        suite = []
        for cid in (1, 2):
            p = DATA_DIR / f"client_{cid}_graphs.pt"
            if p.exists():
                graphs = load_pyg_data(str(p), device="cpu")
                test_g = [g for g in graphs if getattr(g, "split", "test") == "test"]
                suite.extend(test_g[:40])
        ddos_p = DATA_DIR / "ddos_attack_samples.pt"
        if ddos_p.exists():
            ddos_g = load_pyg_data(str(ddos_p), device="cpu")
            suite.extend(ddos_g)
        return suite

    def get_validation_suite(self) -> List[Any]:
        """Build complete validation suite including independent unseen graphs for any dynamically added 5th+ classes."""
        suite = list(self.base_validation_graphs)
        if self.normal_val_pool and self.custom_class_profiles:
            for cls_idx in sorted(self.custom_class_profiles.keys()):
                if cls_idx >= 4:
                    prof = self.custom_class_profiles[cls_idx]
                    for i in range(12):
                        bg_g = self.normal_val_pool[i % len(self.normal_val_pool)]
                        suite.append(
                            build_novel_attack_graph(
                                bg_graph=bg_g,
                                profile=prof,
                                label_id=cls_idx,
                                attacker_ip=f"192.168.99.{100 + i}",
                                raw_pps=270.0,
                                seed=15000 + cls_idx * 100 + i,
                            )
                        )
        return suite

    def add_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.events_log.insert(0, {"time": ts, "message": message})
        self.events_log = self.events_log[:40]

    def get_edge_latency_averages(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for k, vals in self.edge_latency_records.items():
            out[k] = round(sum(vals) / len(vals), 2) if vals else None
        return out

    def snapshot(self) -> Dict[str, Any]:
        return {
            "server_pod": self.server_pod,
            "model_version": self.model_version,
            "class_names": self.class_names,
            "num_classes": len(self.class_names),
            "global_eval_v1": self.global_eval_v1,
            "global_eval_current": self.global_eval_current,
            "last_aggregation_info": self.last_aggregation_info,
            "clients": self.clients,
            "alerts": self.alerts[:50],
            "cloud_benchmark": self.cloud_benchmark,
            "edge_latency_avg": self.get_edge_latency_averages(),
            "edge_latency_counts": {k: len(v) for k, v in self.edge_latency_records.items()},
            "events_log": self.events_log[:20],
        }


state = CoordinatorState()


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html", context={})


@app.get("/api/state")
async def get_state():
    return JSONResponse(state.snapshot())


@app.get("/api/global_model")
async def download_global_model():
    if not state.active_model_path.exists():
        raise HTTPException(status_code=404, detail="Global model file not found")
    return FileResponse(
        path=str(state.active_model_path),
        filename=f"global_model_{state.model_version}.pth",
        media_type="application/octet-stream",
        headers={
            "X-Model-Version": state.model_version,
            "X-Class-Names": json.dumps(state.class_names, ensure_ascii=True),
            "X-Custom-Profiles": json.dumps(
                {str(k): v for k, v in state.custom_class_profiles.items()}, ensure_ascii=True
            ),
        },
    )


@app.post("/api/distribute_model")
async def distribute_global_model():
    """Push Global Model from Cloud Server to both Edge Client Pods."""
    results = {}
    async with httpx.AsyncClient(timeout=15.0) as client:
        tasks = {
            cid: client.post(f"{url}/api/init_model", json={"version": state.model_version})
            for cid, url in CLIENT_URLS.items()
        }
        responses = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for cid, resp in zip(tasks.keys(), responses):
            if isinstance(resp, Exception):
                results[cid] = {"ok": False, "error": str(resp)}
            elif resp.status_code == 200:
                data = resp.json()
                results[cid] = {"ok": True, "data": data}
                state.clients[cid]["online"] = True
                state.clients[cid]["model_loaded"] = True
                state.clients[cid]["current_model_version"] = data.get("model_version", state.model_version)
                if "class_names" in data:
                    state.clients[cid]["class_names"] = data["class_names"]
                    state.clients[cid]["num_classes"] = len(data["class_names"])
                if "pod_hostname" in data:
                    state.clients[cid]["pod_hostname"] = data["pod_hostname"]
                if "pod_ip" in data:
                    state.clients[cid]["pod_ip"] = data["pod_ip"]
            else:
                results[cid] = {"ok": False, "error": f"HTTP {resp.status_code}"}

    state.add_log(
        f"Đã phát tán Global Model {state.model_version} ({len(state.class_names)} lớp) xuống 2 Pod Edge Client."
    )
    await ws_manager.broadcast({"type": "state_update", "state": state.snapshot()})
    return {"status": "ok", "model_version": state.model_version, "results": results}


@app.post("/api/bootstrap_all")
async def bootstrap_all():
    """1-Click Quick Bootstrap: Push Global Model AND trigger Local Dataset loading on both Clients."""
    results = {}
    async with httpx.AsyncClient(timeout=25.0) as client:
        for cid, url in CLIENT_URLS.items():
            try:
                r_model = await client.post(f"{url}/api/init_model", json={"version": state.model_version})
                r_data = await client.post(f"{url}/api/init_dataset")
                ok = r_model.status_code == 200 and r_data.status_code == 200
                d_info = r_data.json() if r_data.status_code == 200 else {}
                state.clients[cid]["online"] = ok
                state.clients[cid]["model_loaded"] = r_model.status_code == 200
                state.clients[cid]["current_model_version"] = state.model_version
                state.clients[cid]["dataset_loaded"] = r_data.status_code == 200
                if "dataset_summary" in d_info:
                    state.clients[cid]["dataset_summary"] = d_info["dataset_summary"]
                if "pod_hostname" in d_info:
                    state.clients[cid]["pod_hostname"] = d_info["pod_hostname"]
                if "pod_ip" in d_info:
                    state.clients[cid]["pod_ip"] = d_info["pod_ip"]
                results[cid] = {"ok": ok}
            except Exception as exc:
                results[cid] = {"ok": False, "error": str(exc)}

    state.add_log(
        f"Khởi tạo nhanh toàn hệ thống hoàn tất: Global Model {state.model_version} (Cloud -> Edge) & Dữ liệu Đồ thị cục bộ tại 2 Pod."
    )
    await ws_manager.broadcast({"type": "state_update", "state": state.snapshot()})
    return {"status": "ok", "results": results}


@app.post("/api/client_telemetry")
async def receive_client_telemetry(payload: Dict[str, Any]):
    """Receive live Pod telemetry and local training status from Edge Clients (0 bytes raw data)."""
    cid = str(payload.get("client_id", ""))
    if cid not in state.clients:
        raise HTTPException(status_code=400, detail="Invalid client_id")

    entry = state.clients[cid]
    entry["online"] = True
    for field in (
        "domain_name",
        "pod_hostname",
        "pod_ip",
        "cpu_limit",
        "mem_limit",
        "rss_memory_mb",
        "model_loaded",
        "current_model_version",
        "num_classes",
        "class_names",
        "dataset_loaded",
        "dataset_summary",
        "training_state",
        "current_epoch",
        "total_epochs",
        "last_loss",
        "last_acc",
    ):
        if field in payload and payload[field] is not None:
            entry[field] = payload[field]

    entry["raw_data_bytes_received"] = 0

    if payload.get("log_message"):
        state.add_log(f"[Client {cid} - {entry['domain_name']}] {payload['log_message']}")

    await ws_manager.broadcast({"type": "state_update", "state": state.snapshot()})
    return {"status": "ok"}


@app.post("/api/upload_weights/{client_id}")
async def upload_weights(
    client_id: str,
    file: UploadFile = File(...),
    has_new_class: str = Form("false"),
    domain_name: str = Form(""),
    train_acc: float = Form(0.0),
    class_names_json: str = Form(""),
    custom_profiles_json: str = Form(""),
    trained_class_name: str = Form(""),
):
    cid = str(client_id)
    if cid not in state.clients:
        raise HTTPException(status_code=400, detail="client_id must be 1 or 2")

    raw_bytes = await file.read()
    try:
        loaded_sd = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
        sd_k = infer_num_classes_from_state_dict(loaded_sd)
        test_model = BotnetGAT(num_classes=sd_k)
        test_model.load_state_dict(loaded_sd, strict=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .pth state_dict: {exc}")

    parsed_names = list(state.class_names)
    if class_names_json:
        try:
            parsed_names = normalize_class_names(json.loads(class_names_json), min_len=sd_k)[:sd_k]
        except Exception:
            parsed_names = normalize_class_names(state.class_names, min_len=sd_k)[:sd_k]
    else:
        parsed_names = normalize_class_names(state.class_names, min_len=sd_k)[:sd_k]

    parsed_profiles: Dict[int, str] = {}
    if custom_profiles_json:
        try:
            for k_s, v_p in json.loads(custom_profiles_json).items():
                parsed_profiles[int(k_s)] = str(v_p)
        except Exception:
            pass

    new_cls_flag = str(has_new_class).lower() in ("true", "1", "yes") or (sd_k > len(state.class_names))
    state.uploaded_weights[cid] = loaded_sd
    state.uploaded_class_names[cid] = parsed_names
    state.uploaded_custom_profiles[cid] = parsed_profiles

    client_save_path = DATA_DIR / f"client_{cid}_uploaded.pth"
    with open(client_save_path, "wb") as f_out:
        f_out.write(raw_bytes)

    entry = state.clients[cid]
    entry["online"] = True
    if domain_name:
        entry["domain_name"] = domain_name
    entry["weights_uploaded"] = True
    entry["has_new_class"] = new_cls_flag
    entry["trained_class_name"] = trained_class_name or (parsed_names[-1] if sd_k > 4 else "DDoS")
    entry["uploaded_num_classes"] = sd_k
    entry["class_names"] = parsed_names
    entry["num_classes"] = sd_k
    entry["upload_time"] = datetime.now().strftime("%H:%M:%S")
    entry["weight_size_kb"] = round(len(raw_bytes) / 1024.0, 1)
    if train_acc > 0:
        entry["last_acc"] = round(train_acc, 2)

    cls_note = (
        f"TRI THỨC MỚI '{entry['trained_class_name']}' ({sd_k} lớp)"
        if new_cls_flag
        else f"Trọng số miền ({sd_k} lớp)"
    )
    state.add_log(
        f"Đã nhận ma trận trọng số từ Client {cid} ({entry['domain_name']}) - {entry['weight_size_kb']} KB ({cls_note}). Dữ liệu thô nhận: 0 Byte."
    )

    await ws_manager.broadcast({
        "type": "weights_uploaded",
        "client_id": cid,
        "has_new_class": new_cls_flag,
        "state": state.snapshot(),
    })
    return {
        "status": "uploaded",
        "client_id": cid,
        "has_new_class": new_cls_flag,
        "num_classes": sd_k,
        "weight_size_kb": entry["weight_size_kb"],
    }


@app.post("/api/aggregate")
async def aggregate_weights():
    """
    Execute Class-Incremental Priority Weighted FedAvg:
      - Supports merging models with heterogeneous output dimensions (e.g. 5-class Client 1 + 4-class Client 2 -> 5-class Global Model!).
      - Preserves newly taught Zero-Day / 5th+ class knowledge (85% priority weight on shared backbone + 100% on newly created head rows).
      - Saves pure-tensor global_model_v2.pth, updates validation chart across all classes, and hot-reloads both Clients.
    """
    if not state.uploaded_weights:
        raise HTTPException(
            status_code=400,
            detail="Chưa có Client nào tải trọng số lên Server! Hãy bấm Upload Trọng số từ ít nhất 1 Client.",
        )

    sd1 = state.uploaded_weights.get("1", copy.deepcopy(state.current_state_dict))
    sd2 = state.uploaded_weights.get("2", copy.deepcopy(state.current_state_dict))
    c1_new = state.clients["1"]["weights_uploaded"] and state.clients["1"]["has_new_class"]
    c2_new = state.clients["2"]["weights_uploaded"] and state.clients["2"]["has_new_class"]

    c1_label = state.clients["1"].get("trained_class_name") or "Lớp mới"
    c2_label = state.clients["2"].get("trained_class_name") or "Lớp mới"

    if c1_new and not c2_new:
        w1, w2 = 0.85, 0.15
        strategy = f"Class-Incremental FedAvg ưu tiên: 85% Client 1 ({c1_label}) + 15% Client 2"
    elif c2_new and not c1_new:
        w1, w2 = 0.15, 0.85
        strategy = f"Class-Incremental FedAvg ưu tiên: 15% Client 1 + 85% Client 2 ({c2_label})"
    else:
        w1, w2 = 0.50, 0.50
        strategy = "Heterogeneous FedAvg cân bằng: 50% Client 1 + 50% Client 2"

    aggregated_sd = weighted_heterogeneous_fed_avg([sd1, sd2], [w1, w2])
    new_k = infer_num_classes_from_state_dict(aggregated_sd)

    # Unify class_names and custom_class_profiles up to new_k
    merged_names = list(state.class_names)
    for cid_check in ("1", "2"):
        c_names = state.uploaded_class_names.get(cid_check, [])
        for idx, cname in enumerate(c_names):
            if idx >= len(merged_names):
                merged_names.append(cname)
            elif idx >= 4 and cname and not cname.startswith("Custom_Attack_"):
                merged_names[idx] = cname
        for k_idx, prof_val in state.uploaded_custom_profiles.get(cid_check, {}).items():
            state.custom_class_profiles[k_idx] = prof_val

    state.class_names = normalize_class_names(merged_names, min_len=new_k)[:new_k]
    expand_model_classes(state.global_model, new_k)
    state.current_state_dict = aggregated_sd
    state.global_model.load_state_dict(state.current_state_dict, strict=True)
    state.global_model.eval()

    state.version_num = max(2, state.version_num + 1) if state.model_version != "v1" else 2
    state.model_version = f"v{state.version_num}"
    save_path = DATA_DIR / "global_model_v2.pth"
    torch.save(state.current_state_dict, str(save_path))
    state.active_model_path = save_path

    # Re-evaluate BOTH v1 baseline (0% on DDoS & any 5th+ class) and current Global Model across all active classes!
    val_suite = state.get_validation_suite()
    state.global_eval_v1 = evaluate_four_classes(
        state.v1_ref_model, val_suite, device="cpu", class_names=state.class_names
    )
    state.global_eval_current = evaluate_four_classes(
        state.global_model, val_suite, device="cpu", class_names=state.class_names
    )

    state.last_aggregation_info = {
        "new_version": state.model_version,
        "num_classes": len(state.class_names),
        "class_names": state.class_names,
        "w1": w1,
        "w2": w2,
        "strategy": strategy,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }

    for cid in ("1", "2"):
        state.clients[cid]["weights_uploaded"] = False
        state.clients[cid]["has_new_class"] = False
        state.clients[cid]["training_state"] = "IDLE"
    state.uploaded_weights.clear()
    state.uploaded_class_names.clear()
    state.uploaded_custom_profiles.clear()

    # Push hot-reload notification to both Client 1 & Client 2
    reload_results = {}
    async with httpx.AsyncClient(timeout=20.0) as client:
        tasks = {
            cid: client.post(f"{url}/api/reload_model", json={"version": state.model_version})
            for cid, url in CLIENT_URLS.items()
        }
        responses = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for cid, resp in zip(tasks.keys(), responses):
            if isinstance(resp, Exception):
                reload_results[cid] = {"ok": False, "error": str(resp)}
            elif resp.status_code == 200:
                r_json = resp.json()
                reload_results[cid] = {"ok": True, "data": r_json}
                state.clients[cid]["model_loaded"] = True
                state.clients[cid]["current_model_version"] = state.model_version
                state.clients[cid]["class_names"] = state.class_names
                state.clients[cid]["num_classes"] = len(state.class_names)
            else:
                reload_results[cid] = {"ok": False, "error": f"HTTP {resp.status_code}"}

    state.add_log(
        f"Đã tổng hợp {state.model_version} ({len(state.class_names)} lớp: {', '.join(state.class_names)} | {strategy}) & tự động push Hot-Reload xuống cả 2 Pod Client!"
    )

    await ws_manager.broadcast({
        "type": "aggregation_complete",
        "model_version": state.model_version,
        "class_names": state.class_names,
        "aggregation_info": state.last_aggregation_info,
        "reload_results": reload_results,
        "state": state.snapshot(),
    })
    return {
        "status": "aggregated",
        "model_version": state.model_version,
        "class_names": state.class_names,
        "aggregation_info": state.last_aggregation_info,
        "global_eval_current": state.global_eval_current,
        "reload_results": reload_results,
    }


@app.post("/api/alert")
async def receive_alert(alert: Dict[str, Any]):
    """Receive anonymized XAI alert from Edge Client and broadcast in real time to SOC Dashboard."""
    required = [
        "domain",
        "predicted_class",
        "confidence",
        "xai_method",
        "anonymized_subgraph",
        "fidelity_plus",
        "fidelity_minus",
        "sparsity",
        "edge_latency_ms",
    ]
    for field in required:
        if field not in alert:
            raise HTTPException(status_code=400, detail=f"Missing required field: {field}")

    alert_entry = {
        "alert_id": f"ALT-{len(state.alerts) + 1:04d}",
        "client_id": str(alert.get("client_id", "1")),
        "domain": alert["domain"],
        "timestamp": alert.get("timestamp") or datetime.now().strftime("%H:%M:%S"),
        "model_version": alert.get("model_version", state.model_version),
        "predicted_class": alert["predicted_class"],
        "raw_predicted_class": alert.get("raw_predicted_class", alert["predicted_class"]),
        "confidence": float(alert["confidence"]),
        "entropy_norm": float(alert.get("entropy_norm", 0.0)),
        "is_anomaly": bool(alert.get("is_anomaly", alert["predicted_class"] != "Normal")),
        "anomaly_type": alert.get("anomaly_type", "NONE"),
        "anomaly_note": alert.get("anomaly_note", ""),
        "xai_method": alert["xai_method"],
        "anonymized_subgraph": alert["anonymized_subgraph"],
        "fidelity_plus": float(alert["fidelity_plus"]),
        "fidelity_minus": float(alert["fidelity_minus"]),
        "sparsity": float(alert["sparsity"]),
        "edge_latency_ms": float(alert["edge_latency_ms"]),
    }

    method_name = alert_entry["xai_method"]
    if "GNN" in method_name:
        state.edge_latency_records["GNNExplainer"].append(alert_entry["edge_latency_ms"])
    else:
        state.edge_latency_records["Attention Rollout"].append(alert_entry["edge_latency_ms"])

    state.alerts.insert(0, alert_entry)
    state.alerts = state.alerts[:100]

    state.add_log(
        f"Cảnh báo XAI từ {alert_entry['domain']}: {alert_entry['predicted_class']} ({alert_entry['confidence']*100:.1f}%) | {alert_entry['xai_method']} ({alert_entry['edge_latency_ms']:.1f} ms, IP đã ẩn danh)."
    )

    await ws_manager.broadcast({
        "type": "new_alert",
        "alert": alert_entry,
        "edge_latency_avg": state.get_edge_latency_averages(),
        "state": state.snapshot(),
    })
    return {"status": "received", "alert_id": alert_entry["alert_id"]}


@app.post("/api/reset_demo")
async def reset_demo(payload: Optional[Dict[str, Any]] = None):
    """Reset system back to STANDBY or v1 (4 base classes) for seamless repeated thesis presentations."""
    mode = (payload or {}).get("mode", "standby")
    state.active_model_path = state.v1_path
    state.model_version = "v1"
    state.version_num = 1
    state.class_names = list(CLASS_NAMES)
    state.custom_class_profiles.clear()
    expand_model_classes(state.global_model, len(CLASS_NAMES))
    state.current_state_dict = copy.deepcopy(state.v1_state_dict)
    state.global_model.load_state_dict(state.current_state_dict, strict=True)

    val_suite = state.get_validation_suite()
    state.global_eval_v1 = evaluate_four_classes(
        state.v1_ref_model, val_suite, device="cpu", class_names=state.class_names
    )
    state.global_eval_current = copy.deepcopy(state.global_eval_v1)

    state.uploaded_weights.clear()
    state.uploaded_class_names.clear()
    state.uploaded_custom_profiles.clear()
    state.last_aggregation_info = None
    state.alerts.clear()
    state.edge_latency_records = {"GNNExplainer": [], "Attention Rollout": []}

    async with httpx.AsyncClient(timeout=15.0) as client:
        for cid, url in CLIENT_URLS.items():
            try:
                await client.post(f"{url}/api/reset_client", json={"mode": mode})
            except Exception:
                pass
            state.clients[cid]["class_names"] = list(CLASS_NAMES)
            state.clients[cid]["num_classes"] = 4
            if mode == "standby":
                state.clients[cid]["model_loaded"] = False
                state.clients[cid]["current_model_version"] = "Chưa nạp"
                state.clients[cid]["dataset_loaded"] = False
                state.clients[cid]["dataset_summary"] = {}
            else:
                state.clients[cid]["model_loaded"] = True
                state.clients[cid]["current_model_version"] = "v1"
            state.clients[cid]["weights_uploaded"] = False
            state.clients[cid]["has_new_class"] = False
            state.clients[cid]["trained_class_name"] = ""
            state.clients[cid]["training_state"] = "IDLE"

    state.add_log(f"Đã khôi phục hệ thống Demo về trạng thái '{mode.upper()}' (Global Model v1 - 4 lớp gốc).")
    await ws_manager.broadcast({"type": "state_update", "state": state.snapshot()})
    return {"status": "reset", "mode": mode}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "state_update", "state": state.snapshot()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
