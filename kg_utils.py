"""Build, persist, and query the concept knowledge graph."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

def _range_key(mz_min: float, mz_max: float) -> str:
    return f"range:{mz_min:.3f}-{mz_max:.3f}"

def _label_key(label: str) -> str:
    return f"lab:{str(label).strip()}"

def _met_key(name: str, ramp_id: str = "") -> str:
    name = (name or "").strip()
    ramp_id = (ramp_id or "").strip()
    return f"met:{name}|{ramp_id}" if ramp_id else f"met:{name}"

def _path_key(name: str) -> str:
    return f"path:{(name or '').strip()}"

def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)

def _bump_attr(d: Dict[str, Any], k: str, inc: float = 1.0) -> None:
    d[k] = _safe_float(d.get(k, 0.0), 0.0) + float(inc)

@dataclass
class KGConfig:
    graphml_path: str = "kg.graphml"
    json_path: str = "kg.json"
    html_path: Optional[str] = None


class KnowledgeGraphManager:
    """
    Persistent KG with:
    - load() / save()
    - update_from_concepts(concept_json_files)
    - query neighbors (for your next-epoch reasoning agent)
    """

    def __init__(self, cfg: KGConfig):
        self.cfg = cfg
        self.G = nx.MultiDiGraph()

    def load(self) -> None:
        if os.path.exists(self.cfg.graphml_path):
            self.G = nx.read_graphml(self.cfg.graphml_path)
            if not isinstance(self.G, nx.MultiDiGraph):
                mg = nx.MultiDiGraph()
                mg.add_nodes_from(self.G.nodes(data=True))
                for u, v, data in self.G.edges(data=True):
                    mg.add_edge(u, v, **data)
                self.G = mg
        elif os.path.exists(self.cfg.json_path):
            with open(self.cfg.json_path, "r") as f:
                data = json.load(f)
            self.G = nx.node_link_graph(data, directed=True, multigraph=True)
        else:
            self.G = nx.MultiDiGraph()

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.cfg.graphml_path) or ".", exist_ok=True)
        nx.write_graphml(self.G, self.cfg.graphml_path)

        os.makedirs(os.path.dirname(self.cfg.json_path) or ".", exist_ok=True)
        with open(self.cfg.json_path, "w") as f:
            json.dump(nx.node_link_data(self.G), f, indent=2)

        if self.cfg.html_path:
            self._export_html(self.cfg.html_path)

    def _export_html(self, out_path: str) -> None:
        try:
            from pyvis.network import Network
        except Exception:
            return

        net = Network(height="900px", width="100%", directed=True, bgcolor="#111111", font_color="white")
        net.barnes_hut()

        for n, attrs in self.G.nodes(data=True):
            ntype = attrs.get("type", "node")
            title = json.dumps(attrs, ensure_ascii=False)
            net.add_node(n, label=str(n), title=title, group=ntype)

        for u, v, key, attrs in self.G.edges(keys=True, data=True):
            etype = attrs.get("type", "edge")
            title = json.dumps(attrs, ensure_ascii=False)
            w = _safe_float(attrs.get("weight", 1.0), 1.0)
            net.add_edge(u, v, title=title, value=w, label=etype)

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        net.write_html(out_path)

    def _upsert_node(self, node_id: str, ntype: str, **attrs) -> None:
        if not self.G.has_node(node_id):
            self.G.add_node(node_id, type=ntype, **attrs)
        else:
            nd = self.G.nodes[node_id]
            if "type" not in nd:
                nd["type"] = ntype
            for k, v in attrs.items():
                if v is None:
                    continue
                if isinstance(v, str) and v.strip() == "":
                    continue
                nd[k] = v

    def _upsert_edge(self, u: str, v: str, etype: str, epoch: int, weight: float = 1.0, **attrs) -> None:
        """
        Since this is MultiDiGraph, we look for an existing edge with same (u,v,type),
        otherwise create a new one.
        """
        existing_key = None
        for k, d in self.G.get_edge_data(u, v, default={}).items():
            if d.get("type") == etype:
                existing_key = k
                break

        if existing_key is None:
            self.G.add_edge(u, v, type=etype, weight=float(weight), count=1.0, last_seen_epoch=int(epoch), **attrs)
        else:
            d = self.G[u][v][existing_key]
            _bump_attr(d, "count", 1.0)
            d["weight"] = _safe_float(d.get("weight", 0.0), 0.0) + float(weight)
            d["last_seen_epoch"] = int(epoch)
            for k, v2 in attrs.items():
                if v2 is None:
                    continue
                d[k] = v2

    def update_from_concept_payload(self, concept_payload: Dict[str, Any], epoch: int) -> None:
        """
        concept_payload: concept_{k}.json you already write.
        Expected:
          - ranges: list of dicts with
              mz_min, mz_max, class_association,
              ramp: {metabolites:[...], pathways:[...]}
        """
        cid = int(concept_payload.get("concept_id", -1))
        ranges = concept_payload.get("ranges", []) or []

        for rr in ranges:
            mz_min = _safe_float(rr.get("mz_min"))
            mz_max = _safe_float(rr.get("mz_max"))
            if mz_max < mz_min:
                mz_min, mz_max = mz_max, mz_min

            rid = _range_key(mz_min, mz_max)
            self._upsert_node(rid, "mz_range", mz_min=float(mz_min), mz_max=float(mz_max))
            _bump_attr(self.G.nodes[rid], "count", 1.0)
            self.G.nodes[rid]["last_seen_epoch"] = int(epoch)
            lab = str(rr.get("class_association", "mixed"))
            lid = _label_key(lab)
            self._upsert_node(lid, "label", label=lab)
            self._upsert_edge(rid, lid, "HAS_LABEL", epoch=epoch, weight=1.0, concept_id=cid)

            ramp = rr.get("ramp", {}) or {}
            mets = ramp.get("metabolites", []) or []
            pws = ramp.get("pathways", []) or []
            for m in mets:
                mname = str(m.get("name", "") or "")
                mrid = str(m.get("ramp_id", "") or "")
                mid = _met_key(mname, mrid)
                self._upsert_node(mid, "metabolite", name=mname, ramp_id=mrid, lipid_like=bool(m.get("lipid_like", False)))
                _bump_attr(self.G.nodes[mid], "count", 1.0)
                self.G.nodes[mid]["last_seen_epoch"] = int(epoch)

                w = _safe_float(m.get("reims_score", 1.0), 1.0)
                self._upsert_edge(rid, mid, "HAS_METABOLITE", epoch=epoch, weight=w, concept_id=cid, source="ramp")
            for p in pws:
                pname = str(p.get("name", "") or "")
                pid = _path_key(pname)
                self._upsert_node(pid, "pathway", name=pname)
                _bump_attr(self.G.nodes[pid], "count", 1.0)
                self.G.nodes[pid]["last_seen_epoch"] = int(epoch)

                w = _safe_float(p.get("count", 1.0), 1.0)
                self._upsert_edge(rid, pid, "HAS_PATHWAY", epoch=epoch, weight=w, concept_id=cid, source="ramp")
            if bool(concept_payload.get("add_met_to_path_edges", False)):
                pw_ids = [_path_key(str(p.get("name", "") or "")) for p in pws]
                for m in mets:
                    mid = _met_key(str(m.get("name", "") or ""), str(m.get("ramp_id", "") or ""))
                    for pid in pw_ids:
                        if self.G.has_node(mid) and self.G.has_node(pid):
                            self._upsert_edge(mid, pid, "IN_PATHWAY", epoch=epoch, weight=1.0, concept_id=cid, source="ramp")

    def update_from_concept_files(self, concept_dir: str, epoch: int) -> None:
        if not concept_dir or not os.path.isdir(concept_dir):
            return
        files = sorted([f for f in os.listdir(concept_dir) if f.endswith(".json") and f.startswith("concept_")])
        for fn in files:
            path = os.path.join(concept_dir, fn)
            try:
                with open(path, "r") as f:
                    payload = json.load(f)
                if isinstance(payload, dict):
                    self.update_from_concept_payload(payload, epoch=epoch)
            except Exception:
                continue

    def neighbors(self, node_id: str, hops: int = 1) -> Dict[str, Any]:
        """
        Return subgraph around a node for visualization / agent checks.
        """
        if not self.G.has_node(node_id):
            return {"node": node_id, "exists": False, "nodes": [], "edges": []}
        frontier = {node_id}
        visited = {node_id}
        for _ in range(max(1, int(hops))):
            nxt = set()
            for n in frontier:
                nxt.update(self.G.successors(n))
                nxt.update(self.G.predecessors(n))
            nxt = nxt - visited
            visited |= nxt
            frontier = nxt

        sg = self.G.subgraph(visited).copy()
        return {
            "node": node_id,
            "exists": True,
            "nodes": [{"id": n, **sg.nodes[n]} for n in sg.nodes()],
            "edges": [{"u": u, "v": v, **d} for u, v, k, d in sg.edges(keys=True, data=True)],
        }
