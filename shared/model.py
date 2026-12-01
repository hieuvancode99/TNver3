import time
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

CLASS_NAMES = ['Normal', 'DDoS', 'DoS', 'Reconnaissance']
EDGE_FEATURE_COLS = [
    'proto',
    'stddev',
    'N_IN_Conn_P_SrcIP',
    'min',
    'state_number',
    'mean',
    'N_IN_Conn_P_DstIP',
    'drate',
    'srate',
    'max',
]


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

    def forward(self, x, edge_index, edge_attr=None, batch=None, return_attention=False):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        node_emb = F.elu(self.node_encoder(x))
        if edge_attr is not None and edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            edge_emb = F.elu(self.edge_encoder(edge_attr))
            node_edge_sum = torch.zeros(x.size(0), edge_emb.size(1), device=x.device, dtype=edge_emb.dtype)
            deg = torch.zeros(x.size(0), 1, device=x.device, dtype=edge_emb.dtype)
            ones = torch.ones(edge_emb.size(0), 1, device=x.device, dtype=edge_emb.dtype)
            node_edge_sum.index_add_(0, src, edge_emb)
            node_edge_sum.index_add_(0, dst, edge_emb)
            deg.index_add_(0, src, ones)
            deg.index_add_(0, dst, ones)
            node_edge_mean = node_edge_sum / deg.clamp(min=1.0)
        else:
            node_edge_mean = torch.zeros_like(node_emb)
        h = torch.cat([node_emb, node_edge_mean], dim=-1)
        h = F.dropout(h, p=0.15, training=self.training)
        if return_attention:
            h, (ei1, alpha1) = self.gat1(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            h = F.elu(self.norm1(h))
            h, (ei2, alpha2) = self.gat2(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            h = F.elu(self.norm2(h))
            graph_emb = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
            return self.classifier(graph_emb), [(ei1, alpha1), (ei2, alpha2)]
        else:
            h = F.elu(self.norm1(self.gat1(h, edge_index, edge_attr=edge_attr)))
            h = F.elu(self.norm2(self.gat2(h, edge_index, edge_attr=edge_attr)))
            graph_emb = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
            return self.classifier(graph_emb)


def load_model_state(path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Load PyTorch .pth state_dict safely with weights_only=True."""
    return torch.load(path, map_location=device, weights_only=True)


def load_pyg_data(path: str, device: str = "cpu") -> List[Data]:
    """Load PyTorch Geometric .pt graph list with weights_only=False."""
    graphs = torch.load(path, map_location=device, weights_only=False)
    return list(graphs)


@torch.no_grad()
def predict_graph(model: BotnetGAT, g: Data, device: str = "cpu") -> Dict[str, Any]:
    """Run single-graph inference and return predicted class, confidence, and probability map."""
    model.eval()
    x = g.x.to(device)
    edge_index = g.edge_index.to(device)
    edge_attr = g.edge_attr.to(device) if g.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    logits = model(x, edge_index, edge_attr=edge_attr, batch=batch_vec)
    probs_tensor = torch.softmax(logits, dim=-1)[0]
    pred_idx = int(probs_tensor.argmax().item())
    confidence = float(probs_tensor[pred_idx].item())

    probs_map = {
        CLASS_NAMES[i]: round(float(probs_tensor[i].item()) * 100.0, 2)
        for i in range(len(CLASS_NAMES))
    }
    return {
        "pred_idx": pred_idx,
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100.0, 2),
        "probabilities": probs_map,
    }


@torch.no_grad()
def evaluate_four_classes(model: BotnetGAT, graphs: List[Data], device: str = "cpu") -> Dict[str, Any]:
    """Evaluate overall accuracy and per-class accuracy across all 4 classes."""
    model.eval()
    correct_by_cls = {i: 0 for i in range(len(CLASS_NAMES))}
    total_by_cls = {i: 0 for i in range(len(CLASS_NAMES))}

    for g in graphs:
        y_true = int(g.y.item()) if torch.is_tensor(g.y) else int(g.y)
        if y_true not in total_by_cls:
            continue
        x = g.x.to(device)
        edge_index = g.edge_index.to(device)
        edge_attr = g.edge_attr.to(device) if g.edge_attr is not None else None
        batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)
        logits = model(x, edge_index, edge_attr=edge_attr, batch=batch_vec)
        pred = int(logits.argmax(dim=-1).item())

        total_by_cls[y_true] += 1
        if pred == y_true:
            correct_by_cls[y_true] += 1

    per_class_acc = {}
    total_correct = 0
    total_samples = 0
    for i, cname in enumerate(CLASS_NAMES):
        cnt = total_by_cls[i]
        corr = correct_by_cls[i]
        total_correct += corr
        total_samples += cnt
        per_class_acc[cname] = round((corr / cnt) * 100.0, 2) if cnt > 0 else 0.0

    overall_acc = round((total_correct / total_samples) * 100.0, 2) if total_samples > 0 else 0.0
    return {
        "overall_acc": overall_acc,
        "per_class_acc": per_class_acc,
        "counts": {CLASS_NAMES[i]: total_by_cls[i] for i in range(len(CLASS_NAMES))},
    }


@torch.no_grad()
def compute_attention_rollout(
    model: BotnetGAT, g: Data, device: str = "cpu"
) -> Tuple[torch.Tensor, float]:
    """Compute Attention Rollout edge importance scores [0, 1] and CPU latency (ms)."""
    model.eval()
    x = g.x.to(device)
    edge_index = g.edge_index.to(device)
    edge_attr = g.edge_attr.to(device) if g.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    t0 = time.perf_counter()
    _, attn_list = model(x, edge_index, edge_attr=edge_attr, batch=batch_vec, return_attention=True)
    num_nodes = x.size(0)
    rollout = torch.eye(num_nodes, device=device)
    for (ei, alpha) in attn_list:
        alpha_mean = alpha.mean(dim=-1)
        A = torch.zeros((num_nodes, num_nodes), device=device)
        A[ei[1], ei[0]] = alpha_mean
        A_res = 0.5 * A + 0.5 * torch.eye(num_nodes, device=device)
        A_res = A_res / A_res.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = torch.matmul(A_res, rollout)
    edge_scores = rollout[edge_index[1], edge_index[0]]
    edge_scores = (edge_scores - edge_scores.min()) / (edge_scores.max() - edge_scores.min() + 1e-8)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return edge_scores, latency_ms


def run_gnn_explainer(
    model: BotnetGAT, g: Data, epochs: int = 60, lr: float = 0.01, device: str = "cpu"
) -> Tuple[torch.Tensor, float]:
    """Run GNNExplainer on Edge CPU (default 60 epochs) and return normalized edge mask + latency (ms)."""
    model.eval()
    x = g.x.to(device)
    edge_index = g.edge_index.to(device)
    edge_attr = g.edge_attr.to(device) if g.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, lr=lr),
        explanation_type='model',
        node_mask_type=None,
        edge_mask_type='object',
        model_config=dict(
            mode='multiclass_classification',
            task_level='graph',
            return_type='raw',
        ),
    )

    t0 = time.perf_counter()
    exp = explainer(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch_vec)
    raw_mask = exp.edge_mask.detach()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Keep raw_mask for metric fidelity consistency, plus normalized copy for clean thresholding/UI
    return raw_mask, latency_ms


@torch.no_grad()
def eval_subgraph_metrics(
    model: BotnetGAT,
    g: Data,
    edge_scores: torch.Tensor,
    target_cls: int,
    threshold: float = 0.5,
    device: str = "cpu",
) -> Tuple[float, float, float]:
    """Compute Fidelity+, Fidelity-, and Sparsity (%) matching Colab benchmark definitions."""
    model.eval()
    x = g.x.to(device)
    edge_index = g.edge_index.to(device)
    edge_attr = g.edge_attr.to(device)
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)
    scores = edge_scores.to(device)

    num_edges = edge_index.size(1)
    if num_edges <= 1:
        prob_orig = torch.softmax(model(x, edge_index, edge_attr=edge_attr, batch=batch_vec), dim=-1)[0, target_cls].item()
        return round(prob_orig, 4), 0.0, 0.0

    important_mask = scores > threshold
    if important_mask.sum() == 0:
        important_mask[scores.argmax()] = True
    if important_mask.sum() == num_edges:
        important_mask[scores.argmin()] = False

    important_edges = important_mask.nonzero(as_tuple=True)[0]
    sparsity = (1.0 - (len(important_edges) / float(num_edges))) * 100.0

    prob_orig = torch.softmax(
        model(x, edge_index, edge_attr=edge_attr, batch=batch_vec), dim=-1
    )[0, target_cls].item()
    fid_plus = torch.softmax(
        model(x, edge_index[:, important_mask], edge_attr=edge_attr[important_mask], batch=batch_vec),
        dim=-1,
    )[0, target_cls].item()
    prob_drop = torch.softmax(
        model(x, edge_index[:, ~important_mask], edge_attr=edge_attr[~important_mask], batch=batch_vec),
        dim=-1,
    )[0, target_cls].item()
    fid_minus = prob_orig - prob_drop

    return round(float(fid_plus), 4), round(float(fid_minus), 4), round(float(sparsity), 2)


def explain_and_anonymize(
    model: BotnetGAT,
    g: Data,
    method: str = "attention_rollout",
    gnn_epochs: int = 60,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Execute XAI explanation at Edge CPU, compute Fidelity+/Fidelity-/Sparsity/Latency,
    and build both:
      1. local_subgraph (with real IPs for Edge Domain UI only)
      2. anonymized_subgraph (IPs strictly replaced with Node_1..Node_N for Cloud SOC Dashboard)
    """
    pred_info = predict_graph(model, g, device=device)
    target_cls = pred_info["pred_idx"]

    method_key = method.strip().lower()
    if method_key in ("gnn_explainer", "gnnexplainer", "gnn"):
        raw_scores, latency_ms = run_gnn_explainer(model, g, epochs=gnn_epochs, device=device)
        xai_label = "GNNExplainer"
    else:
        raw_scores, latency_ms = compute_attention_rollout(model, g, device=device)
        xai_label = "Attention Rollout"

    fid_plus, fid_minus, sparsity = eval_subgraph_metrics(
        model, g, raw_scores, target_cls=target_cls, threshold=0.5, device=device
    )

    # Min-max normalize scores to [0, 1] for visual rendering
    s_min = float(raw_scores.min().item())
    s_max = float(raw_scores.max().item())
    if s_max - s_min > 1e-8:
        vis_scores = ((raw_scores - s_min) / (s_max - s_min)).cpu().numpy()
    else:
        vis_scores = np.full(raw_scores.shape, 0.5, dtype=np.float32)

    num_nodes = int(g.x.size(0))
    ip_list = list(getattr(g, "ip_list", [f"10.0.0.{i+1}" for i in range(num_nodes)]))
    if len(ip_list) < num_nodes:
        ip_list.extend([f"10.0.0.{i+1}" for i in range(len(ip_list), num_nodes)])

    ei = g.edge_index.cpu().numpy()
    pair_stats: Dict[Tuple[int, int], Dict[str, Any]] = {}
    node_max_score = np.zeros(num_nodes, dtype=np.float32)
    node_out_flows = np.zeros(num_nodes, dtype=np.int32)
    node_in_flows = np.zeros(num_nodes, dtype=np.int32)

    for idx in range(ei.shape[1]):
        u = int(ei[0, idx])
        v = int(ei[1, idx])
        sc = float(vis_scores[idx])
        node_max_score[u] = max(node_max_score[u], sc)
        node_max_score[v] = max(node_max_score[v], sc)
        node_out_flows[u] += 1
        node_in_flows[v] += 1

        key = (u, v)
        if key not in pair_stats:
            pair_stats[key] = {"flows": 1, "max_score": sc, "sum_score": sc}
        else:
            pair_stats[key]["flows"] += 1
            pair_stats[key]["max_score"] = max(pair_stats[key]["max_score"], sc)
            pair_stats[key]["sum_score"] += sc

    local_nodes = []
    anon_nodes = []
    for i in range(num_nodes):
        anon_id = f"Node_{i + 1}"
        imp = round(float(node_max_score[i]), 4)
        out_f = int(node_out_flows[i])
        in_f = int(node_in_flows[i])
        role = "high_risk" if imp >= 0.65 else ("medium_risk" if imp >= 0.4 else "normal_iot")

        local_nodes.append({
            "id": anon_id,
            "real_ip": str(ip_list[i]),
            "label": f"{ip_list[i]}\n({anon_id})",
            "importance": imp,
            "out_flows": out_f,
            "in_flows": in_f,
            "role": role,
        })
        anon_nodes.append({
            "id": anon_id,
            "label": anon_id,
            "importance": imp,
            "out_flows": out_f,
            "in_flows": in_f,
            "role": role,
        })

    local_edges = []
    anon_edges = []
    for edge_id, ((u, v), st) in enumerate(pair_stats.items(), start=1):
        weight = round(float(st["max_score"]), 4)
        avg_weight = round(float(st["sum_score"] / st["flows"]), 4)
        flows = int(st["flows"])
        src_anon = f"Node_{u + 1}"
        dst_anon = f"Node_{v + 1}"

        edge_common = {
            "id": f"E_{edge_id}",
            "from": src_anon,
            "to": dst_anon,
            "weight": weight,
            "avg_weight": avg_weight,
            "flows": flows,
            "important": bool(weight >= 0.55),
        }
        anon_edges.append(edge_common)
        local_edges.append({
            **edge_common,
            "src_ip": str(ip_list[u]),
            "dst_ip": str(ip_list[v]),
        })

    return {
        "prediction": pred_info,
        "xai_method": xai_label,
        "fidelity_plus": fid_plus,
        "fidelity_minus": fid_minus,
        "sparsity": sparsity,
        "edge_latency_ms": round(float(latency_ms), 2),
        "local_subgraph": {
            "nodes": local_nodes,
            "edges": local_edges,
            "total_raw_edges": int(ei.shape[1]),
        },
        "anonymized_subgraph": {
            "privacy_notice": "All real IPv4/IPv6 addresses were anonymized at the Edge Pod before transmission.",
            "nodes": anon_nodes,
            "edges": anon_edges,
            "total_raw_edges": int(ei.shape[1]),
        },
    }
