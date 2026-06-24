"""Query a RaMP SQLite database for metabolites and pathways in an m/z interval."""

from __future__ import annotations

import glob
import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROTON_MASS = 1.007276466812

DEFAULT_ADDUCTS = [
    ("[M+H]+",    "positive",  1,  PROTON_MASS),
    ("[M+Na]+",   "positive",  1,  22.989218),
    ("[M+K]+",    "positive",  1,  38.963158),
    ("[M+NH4]+",  "positive",  1,  18.033823),
    ("[M+2H]2+",  "positive",  2,  2 * PROTON_MASS),
    ("[M-H]-",      "negative", -1, -PROTON_MASS),
    ("[M+Cl]-",     "negative", -1, 34.969402),
    ("[M+FA-H]-",   "negative", -1, 44.998201),
]


def ppm_to_da(mass: float, ppm: float) -> float:
    return abs(mass) * (ppm * 1e-6)


def neutral_mass_range_from_mz_range(
    mz_min: float,
    mz_max: float,
    adduct_delta_mass: float,
    charge: int
) -> Tuple[float, float]:
    z = abs(int(charge))
    m_min = mz_min * z - adduct_delta_mass
    m_max = mz_max * z - adduct_delta_mass
    return (min(m_min, m_max), max(m_min, m_max))

def _looks_like_sqlite(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    lower = path.lower()
    return lower.endswith(".sqlite") or lower.endswith(".db") or lower.endswith(".sqlite3")


def auto_find_ramp_sqlite(search_roots: Optional[List[str]] = None) -> Optional[str]:
    if search_roots is None:
        home = os.path.expanduser("~")
        search_roots = [
            os.getcwd(),
            home,
            os.path.join(home, ".cache"),
            os.path.join(home, "Library", "Caches"),
            os.path.join(home, "AppData", "Local"),
            os.path.join(home, "AppData", "Roaming"),
        ]

    patterns = [
        "**/*RaMP*/*.sqlite*",
        "**/*RaMP*.sqlite*",
        "**/*ramp*/*.sqlite*",
        "**/*ramp*.sqlite*",
        "**/*ramp*.db",
        "**/*RaMP*.db",
    ]

    candidates: List[str] = []
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for pat in patterns:
            candidates.extend(glob.glob(os.path.join(root, pat), recursive=True))

    candidates = [c for c in candidates if _looks_like_sqlite(c)]
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def resolve_db_path(db_path: Optional[str]) -> str:
    if db_path is None:
        db_path = os.environ.get("RAMP_DB_PATH") or auto_find_ramp_sqlite()
    if db_path is None:
        raise FileNotFoundError(
            "RaMP SQLite DB not found. Provide --db, or set env var RAMP_DB_PATH to the sqlite file."
        )

    db_path = os.path.expanduser(db_path)

    if os.path.isdir(db_path):
        found = []
        for ext_pat in ("*.sqlite", "*.sqlite3", "*.db", "*.SQLITE", "*.DB"):
            found.extend(glob.glob(os.path.join(db_path, ext_pat)))
        found = [f for f in found if _looks_like_sqlite(f)]
        if not found:
            found = []
            for ext_pat in ("**/*.sqlite*", "**/*.db"):
                found.extend(glob.glob(os.path.join(db_path, ext_pat), recursive=True))
            found = [f for f in found if _looks_like_sqlite(f)]
        if not found:
            raise FileNotFoundError(f"No sqlite/db file found inside directory: {db_path}")
        found.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return found[0]

    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"RaMP SQLite DB path does not exist: {db_path}")

    if not _looks_like_sqlite(db_path):
        raise ValueError(f"File does not look like a sqlite/db: {db_path}")

    return db_path

@dataclass
class RampHit:
    ramp_id: str
    chem_source_id: Optional[str]
    common_name: Optional[str]
    monoisotop_mass: Optional[float]
    formula: Optional[str]
    inchi_key: Optional[str]
    smiles: Optional[str]


@dataclass
class RampAdductWindow:
    adduct: str
    mode: str
    charge: int
    delta_mass: float
    neutral_min: float
    neutral_max: float


class RampDB:
    """
    Schema-robust RaMP sqlite query helper.
    Keeps one connection open for speed.
    Adds REIMS-oriented filtering/scoring.
    """

    def __init__(self, db_path: Optional[str] = None, timeout_s: float = 30.0) -> None:
        self.db_path = resolve_db_path(db_path)
        self.con = sqlite3.connect(self.db_path, timeout=timeout_s)
        self.con.row_factory = sqlite3.Row

        self._tables = self._get_tables()
        self._cols_cache: Dict[str, List[str]] = {}
        self.schema = self._infer_schema()

    def close(self) -> None:
        try:
            self.con.close()
        except Exception:
            pass

    def __enter__(self) -> "RampDB":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        cur = self.con.execute(sql, params)
        return cur.fetchall()

    def _get_tables(self) -> List[str]:
        rows = self._fetchall("SELECT name FROM sqlite_master WHERE type='table';")
        return sorted([str(r["name"]) for r in rows])

    def has_table(self, table: str) -> bool:
        return table in self._tables

    def cols(self, table: str) -> List[str]:
        if table in self._cols_cache:
            return self._cols_cache[table]
        if not self.has_table(table):
            self._cols_cache[table] = []
            return []
        rows = self._fetchall(f"PRAGMA table_info({table});")
        c = [str(r["name"]) for r in rows]
        self._cols_cache[table] = c
        return c

    def _pick_col(self, table: str, candidates: List[str]) -> Optional[str]:
        cols = set(self.cols(table))
        for name in candidates:
            if name in cols:
                return name
        low_map = {c.lower(): c for c in cols}
        for name in candidates:
            k = name.lower()
            if k in low_map:
                return low_map[k]
        return None

    def _infer_schema(self) -> Dict[str, Any]:
        schema: Dict[str, Any] = {}

        if self.has_table("chem_props"):
            schema["chem_props"] = {
                "table": "chem_props",
                "ramp_id": self._pick_col("chem_props", ["ramp_id", "rampId", "rampID"]),
                "chem_source_id": self._pick_col("chem_props", ["chem_source_id", "chemSourceId", "chemSourceID"]),
                "common_name": self._pick_col("chem_props", ["common_name", "commonName", "name"]),
                "monoisotop_mass": self._pick_col("chem_props", ["monoisotop_mass", "monoisotopic_mass", "mono_mass", "monoMass"]),
                "formula": self._pick_col("chem_props", ["formula", "molecular_formula"]),
                "inchi_key": self._pick_col("chem_props", ["inchi_key", "inchikey", "InChIKey"]),
                "smiles": self._pick_col("chem_props", ["iso_smiles", "smiles", "canonical_smiles"]),
            }
        else:
            schema["chem_props"] = None

        if self.has_table("source"):
            schema["source"] = {
                "table": "source",
                "ramp_id": self._pick_col("source", ["rampId", "ramp_id", "rampID"]),
                "source_id": self._pick_col("source", ["sourceId", "source_id"]),
                "type": self._pick_col("source", ["geneOrCompound", "type"]),
            }
        else:
            schema["source"] = None

        schema["pathways"] = None
        if self.has_table("analytehaspathway") and self.has_table("pathway"):
            ap_ramp = self._pick_col("analytehaspathway", ["rampId", "ramp_id"])
            ap_pramp = self._pick_col("analytehaspathway", ["pathwayRampId", "pathway_ramp_id", "pathwayRampID"])

            pw_pramp = self._pick_col("pathway", ["pathwayRampId", "pathway_ramp_id", "pathwayRampID"])
            pw_name = self._pick_col("pathway", ["pathwayName", "pathway_name", "name"])
            pw_type = self._pick_col("pathway", ["type", "pathwaySource", "source"])
            pw_source_id = self._pick_col("pathway", ["sourceId", "pathwayId", "source_id"])
            pw_cat = self._pick_col("pathway", ["pathwayCategory", "pathway_category", "category"])

            if ap_ramp and ap_pramp and pw_pramp and pw_name:
                schema["pathways"] = {
                    "ap_table": "analytehaspathway",
                    "ap_ramp": ap_ramp,
                    "ap_pathway_ramp": ap_pramp,
                    "pw_table": "pathway",
                    "pw_pathway_ramp": pw_pramp,
                    "pw_name": pw_name,
                    "pw_type": pw_type,
                    "pw_source_id": pw_source_id,
                    "pw_category": pw_cat,
                }

        schema["synonyms"] = None
        if self.has_table("analytesynonym"):
            syn_ramp = self._pick_col("analytesynonym", ["rampId", "ramp_id"])
            syn_val = self._pick_col("analytesynonym", ["Synonym", "synonym", "name"])
            if syn_ramp and syn_val:
                schema["synonyms"] = {"table": "analytesynonym", "ramp": syn_ramp, "val": syn_val}

        schema["classes"] = None
        if self.has_table("metabolite_class"):
            c_ramp = self._pick_col("metabolite_class", ["ramp_id", "rampId"])
            c_level = self._pick_col("metabolite_class", ["class_level_name", "level", "classLevel"])
            c_name = self._pick_col("metabolite_class", ["class_name", "name", "className"])
            c_source = self._pick_col("metabolite_class", ["source", "class_source"])
            if c_ramp and c_name:
                schema["classes"] = {"table": "metabolite_class", "ramp": c_ramp, "level": c_level, "name": c_name, "source": c_source}

        return schema

    @staticmethod
    def _chunks(xs: List[str], n: int = 800) -> Iterable[List[str]]:
        for i in range(0, len(xs), n):
            yield xs[i:i + n]

    @staticmethod
    def _norm_text(s: Optional[str]) -> str:
        if not s:
            return ""
        return " ".join(str(s).lower().strip().split())

    @staticmethod
    def _any_kw(text: str, kws: Sequence[str]) -> bool:
        t = text.lower()
        return any(k.lower() in t for k in kws if k)

    @staticmethod
    def _extract_formula_counts(formula: Optional[str]) -> Dict[str, int]:
        """
        Very small parser for formulas like C42H82NO8P, C16H32O2, etc.
        Returns dict: {'c': 42, 'h': 82, 'n': 1, ...}
        """
        if not formula:
            return {}
        s = formula.strip()
        out: Dict[str, int] = {}
        i = 0
        while i < len(s):
            if not s[i].isalpha():
                i += 1
                continue
            elem = s[i]
            i += 1
            if i < len(s) and s[i].islower():
                elem += s[i]
                i += 1
            num = ""
            while i < len(s) and s[i].isdigit():
                num += s[i]
                i += 1
            out[elem.lower()] = int(num) if num else 1
        return out

    def score_reims_hit(
        self,
        hit: RampHit,
        meta_for_hit: Dict[str, Any],
        lipid_keywords: Sequence[str],
        lipid_class_keywords: Sequence[str],
        pathway_keywords: Sequence[str],
        id_boost_sources: Sequence[str],
        weights: Dict[str, float],
    ) -> Tuple[float, List[str]]:
        """
        Returns (score, flags).
        All heuristics are "soft": score is used for ranking/filtering.
        """
        flags: List[str] = []
        score = 0.0

        name = self._norm_text(hit.common_name)
        syns = " ".join(self._norm_text(x) for x in (meta_for_hit.get("synonyms") or []))
        classes = meta_for_hit.get("classes") or []
        pathways = meta_for_hit.get("pathways") or []
        ids = meta_for_hit.get("ids") or []
        class_text = " ".join(self._norm_text(c.get("name")) for c in classes if isinstance(c, dict))
        if class_text:
            if self._any_kw(class_text, lipid_class_keywords):
                score += weights.get("class_lipid", 2.0)
                flags.append("class:lipo")
            if self._any_kw(class_text, ["phospholipid", "glycerophospholipid", "sphingolipid", "fatty acyl", "sterol", "cholest"]):
                score += weights.get("class_structural_lipid", 0.8)
                flags.append("class:structural_lipid")
        text = f"{name} {syns}".strip()
        if text:
            if self._any_kw(text, lipid_keywords):
                score += weights.get("name_lipid", 1.2)
                flags.append("name:lipo")
            if self._any_kw(text, ["peptide", "protein", "oligopeptide", "dna", "rna", "nucleotide polymer"]):
                score -= weights.get("penalty_polymer", 2.0)
                flags.append("penalty:polymer_like")
            if self._any_kw(text, ["drug", "antibiotic", "pesticide", "herbicide", "dye"]):
                score -= weights.get("penalty_xenobiotic", 0.8)
                flags.append("penalty:xenobiotic_like")
        srcids = [self._norm_text(x.get("source_id")) for x in ids if isinstance(x, dict)]
        srcids_join = " ".join(srcids)
        if srcids:
            if self._any_kw(srcids_join, list(id_boost_sources)):
                score += weights.get("has_curated_id", 0.5)
                flags.append("id:curated")
            if "lipidmaps" in srcids_join or "lmid" in srcids_join or "lm:" in srcids_join:
                score += weights.get("id_lipidmaps", 1.5)
                flags.append("id:lipidmaps")
        pw_text = " ".join(self._norm_text(p.get("name")) + " " + self._norm_text(p.get("category")) for p in pathways if isinstance(p, dict))
        if pw_text and self._any_kw(pw_text, pathway_keywords):
            score += weights.get("pathway_lipid", 0.7)
            flags.append("pathway:lipo_related")
        fc = self._extract_formula_counts(hit.formula)
        c = fc.get("c", 0)
        h = fc.get("h", 0)
        o = fc.get("o", 0)
        n = fc.get("n", 0)
        p = fc.get("p", 0)
        if c >= 20 and h >= 30 and o >= 2:
            score += weights.get("formula_long_chain", 0.6)
            flags.append("formula:long_chain")
        if p >= 1 and c >= 20:
            score += weights.get("formula_phospho", 0.8)
            flags.append("formula:phospho")
        if n >= 1 and p >= 1 and c >= 20:
            score += weights.get("formula_gp", 0.4)
            flags.append("formula:gp_like")
        m = hit.monoisotop_mass or 0.0
        if 500 <= m <= 1000:
            score += weights.get("mass_lipid_range", 0.4)
            flags.append("mass:lipidish_range")
        if 100 <= m <= 300:
            score -= weights.get("penalty_low_mass", 0.15)
            flags.append("penalty:low_mass")
        if not isinstance(score, float):
            score = float(score)

        return score, flags

    def is_lipid_like(self, score: float, flags: Sequence[str], min_lipid_score: float) -> bool:
        """
        A pragmatic lipid-like decision: score threshold OR explicit class/id flags.
        """
        if score >= min_lipid_score:
            return True
        fset = set(flags)
        if "class:lipo" in fset or "id:lipidmaps" in fset:
            return True
        return False

    def find_metabolites_by_neutral_mass_window(
        self,
        neutral_min: float,
        neutral_max: float,
        ppm: float = 10.0,
        max_hits: int = 5000
    ) -> List[RampHit]:
        if not self.schema["chem_props"]:
            return []

        cp = self.schema["chem_props"]
        t = cp["table"]
        col_mass = cp["monoisotop_mass"]
        col_rid = cp["ramp_id"]

        if not col_mass or not col_rid:
            return []

        pad = max(ppm_to_da(neutral_min, ppm), ppm_to_da(neutral_max, ppm))
        lo = neutral_min - pad
        hi = neutral_max + pad

        col_chem_source = cp["chem_source_id"]
        col_name = cp["common_name"]
        col_formula = cp["formula"]
        col_inchi = cp["inchi_key"]
        col_smiles = cp["smiles"]

        select_cols = [
            f"{col_rid} AS ramp_id",
            (f"{col_chem_source} AS chem_source_id" if col_chem_source else "NULL AS chem_source_id"),
            (f"{col_name} AS common_name" if col_name else "NULL AS common_name"),
            f"{col_mass} AS monoisotop_mass",
            (f"{col_formula} AS formula" if col_formula else "NULL AS formula"),
            (f"{col_inchi} AS inchi_key" if col_inchi else "NULL AS inchi_key"),
            (f"{col_smiles} AS smiles" if col_smiles else "NULL AS smiles"),
        ]

        sql = f"""
        SELECT {", ".join(select_cols)}
        FROM {t}
        WHERE {col_mass} IS NOT NULL
          AND {col_mass} BETWEEN ? AND ?
        LIMIT ?;
        """

        rows = self._fetchall(sql, (lo, hi, max_hits))
        hits: List[RampHit] = []
        for r in rows:
            hits.append(
                RampHit(
                    ramp_id=str(r["ramp_id"]),
                    chem_source_id=(str(r["chem_source_id"]) if r["chem_source_id"] is not None else None),
                    common_name=(str(r["common_name"]) if r["common_name"] is not None else None),
                    monoisotop_mass=(float(r["monoisotop_mass"]) if r["monoisotop_mass"] is not None else None),
                    formula=(str(r["formula"]) if r["formula"] is not None else None),
                    inchi_key=(str(r["inchi_key"]) if r["inchi_key"] is not None else None),
                    smiles=(str(r["smiles"]) if r["smiles"] is not None else None),
                )
            )
        return hits

    def mz_range_to_candidates(
        self,
        mz_min: float,
        mz_max: float,
        mode: str = "positive",
        ppm: float = 10.0,
        adducts: Optional[List[str]] = None,
        max_hits_per_adduct: int = 5000,
        keep_lipid_only: bool = False,
        min_score: float = 0.0,
        min_lipid_score: float = 1.8,
        topk: Optional[int] = None,
        lipid_keywords: Optional[List[str]] = None,
        lipid_class_keywords: Optional[List[str]] = None,
        pathway_keywords: Optional[List[str]] = None,
        id_boost_sources: Optional[List[str]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        mode = mode.lower().strip()
        if mode not in ("positive", "negative"):
            raise ValueError("mode must be 'positive' or 'negative'")
        lipid_keywords = lipid_keywords or [
            "phosphatidyl", "phosphatidylcholine", "phosphatidylethanolamine", "phosphatidylserine",
            "phosphatidylinositol", "cardiolipin", "plasmalogen",
            "sphingo", "ceramide", "sphingomyelin",
            "triacylglycer", "diacylglycer", "monoacylglycer",
            "fatty acid", "acylcarnitine",
            "cholesterol", "cholesteryl", "bile acid",
            "lysophosph", "lyso",
            "ganglioside", "glycosphingolipid",
            "eicosanoid", "prostaglandin", "leukotriene",
            "pc ", "pe ", "pi ", "ps ", "pg ", "pa ", "tg ", "dg ", "fa ", "sm ", "cer ",
        ]
        lipid_class_keywords = lipid_class_keywords or [
            "lipid", "fatty acyl", "glycerolipid", "glycerophospholipid",
            "sphingolipid", "sterol", "prenol lipid",
            "polyketide",
        ]
        pathway_keywords = pathway_keywords or [
            "lipid", "fatty acid", "beta-oxid", "eicosanoid", "glycerophospholipid",
            "sphingolipid", "sterol", "cholesterol", "bile acid", "arachidon",
        ]
        id_boost_sources = id_boost_sources or ["hmdb:", "kegg:", "chebi:", "lipidmaps:", "pubchem:", "inchikey:"]

        weights = weights or {
            "class_lipid": 2.0,
            "class_structural_lipid": 0.8,
            "name_lipid": 1.2,
            "pathway_lipid": 0.7,
            "has_curated_id": 0.5,
            "id_lipidmaps": 1.5,
            "formula_long_chain": 0.6,
            "formula_phospho": 0.8,
            "formula_gp": 0.4,
            "mass_lipid_range": 0.4,
            "penalty_low_mass": 0.15,
            "penalty_polymer": 2.0,
            "penalty_xenobiotic": 0.8,
        }
        defs = [a for a in DEFAULT_ADDUCTS if a[1] == mode]
        if adducts is not None:
            wanted = set(adducts)
            defs = [a for a in defs if a[0] in wanted]
            if not defs:
                raise ValueError(f"No adduct definitions matched your list: {adducts}")
        windows: List[RampAdductWindow] = []
        for label, amode, charge, delta in defs:
            nmin, nmax = neutral_mass_range_from_mz_range(mz_min, mz_max, delta, charge)
            windows.append(
                RampAdductWindow(
                    adduct=label,
                    mode=amode,
                    charge=int(charge),
                    delta_mass=float(delta),
                    neutral_min=float(nmin),
                    neutral_max=float(nmax),
                )
            )
        by_adduct: Dict[str, List[RampHit]] = {}
        ramp_ids_all: List[str] = []
        for w in windows:
            hits = self.find_metabolites_by_neutral_mass_window(
                neutral_min=w.neutral_min,
                neutral_max=w.neutral_max,
                ppm=ppm,
                max_hits=max_hits_per_adduct,
            )
            by_adduct[w.adduct] = hits
            ramp_ids_all.extend([h.ramp_id for h in hits])

        ramp_ids = sorted(set(ramp_ids_all))
        meta = self._enrich_ramp_ids(ramp_ids)
        flat: List[Dict[str, Any]] = []
        for adduct, hits in by_adduct.items():
            for h in hits:
                m = meta.get(h.ramp_id, {})
                score, flags = self.score_reims_hit(
                    hit=h,
                    meta_for_hit=m,
                    lipid_keywords=lipid_keywords,
                    lipid_class_keywords=lipid_class_keywords,
                    pathway_keywords=pathway_keywords,
                    id_boost_sources=id_boost_sources,
                    weights=weights,
                )

                item = {
                    "adduct": adduct,
                    "ramp_id": h.ramp_id,
                    "name": h.common_name,
                    "chem_source_id": h.chem_source_id,
                    "monoisotopic_mass": h.monoisotop_mass,
                    "formula": h.formula,
                    "inchi_key": h.inchi_key,
                    "smiles": h.smiles,
                    "ids": m.get("ids", []),
                    "synonyms": m.get("synonyms", []),
                    "pathways": m.get("pathways", []),
                    "classes": m.get("classes", []),
                    "reims_score": float(score),
                    "evidence_flags": flags,
                    "lipid_like": bool(self.is_lipid_like(score, flags, min_lipid_score=min_lipid_score)),
                }
                flat.append(item)
        before_n = len(flat)

        if keep_lipid_only:
            flat = [x for x in flat if x.get("lipid_like")]

        if min_score is not None:
            flat = [x for x in flat if float(x.get("reims_score", 0.0)) >= float(min_score)]
        def _rank_key(x: Dict[str, Any]) -> Tuple[float, int, int]:
            flags = set(x.get("evidence_flags") or [])
            bonus = 0
            if "id:lipidmaps" in flags:
                bonus += 2
            if "class:lipo" in flags:
                bonus += 1
            return (float(x.get("reims_score", 0.0)), bonus, 1 if x.get("lipid_like") else 0)

        flat.sort(key=_rank_key, reverse=True)

        if topk is not None and topk > 0:
            flat = flat[: int(topk)]

        result: Dict[str, Any] = {
            "query": {
                "mz_min": mz_min,
                "mz_max": mz_max,
                "mode": mode,
                "ppm": ppm,
                "adducts": [w.__dict__ for w in windows],
                "db_path": self.db_path,
                "schema_detected": self.schema,
                "reims_filtering": {
                    "keep_lipid_only": keep_lipid_only,
                    "min_score": float(min_score),
                    "min_lipid_score": float(min_lipid_score),
                    "topk": int(topk) if topk is not None else None,
                    "weights": weights,
                    "lipid_keywords_n": len(lipid_keywords),
                    "lipid_class_keywords_n": len(lipid_class_keywords),
                    "pathway_keywords_n": len(pathway_keywords),
                },
            },
            "summary": {
                "unique_ramp_ids": len(ramp_ids),
                "hits_per_adduct": {k: len(v) for k, v in by_adduct.items()},
                "flat_hits_before_filter": before_n,
                "flat_hits_after_filter": len(flat),
                "lipid_like_after_filter": sum(1 for x in flat if x.get("lipid_like")),
            },
            "results": flat,
        }

        return result

    def _enrich_ramp_ids(self, ramp_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {rid: {"ids": [], "pathways": [], "synonyms": [], "classes": []} for rid in ramp_ids}
        if not ramp_ids:
            return out
        if self.schema["source"]:
            s = self.schema["source"]
            t = s["table"]
            col_r = s["ramp_id"]
            col_sid = s["source_id"]
            col_type = s["type"]

            if col_r and col_sid:
                for ck in self._chunks(ramp_ids, n=800):
                    placeholders = ",".join(["?"] * len(ck))
                    sql = f"""
                    SELECT
                      {col_r} AS ramp_id,
                      {col_sid} AS source_id,
                      {(col_type + " AS kind") if col_type else "NULL AS kind"}
                    FROM {t}
                    WHERE {col_r} IN ({placeholders});
                    """
                    rows = self._fetchall(sql, tuple(ck))
                    for r in rows:
                        rid = str(r["ramp_id"])
                        if rid in out:
                            out[rid]["ids"].append(
                                {
                                    "source_id": (str(r["source_id"]) if r["source_id"] is not None else None),
                                    "type": (str(r["kind"]) if r["kind"] is not None else None),
                                }
                            )
        if self.schema["pathways"]:
            p = self.schema["pathways"]
            ap_t = p["ap_table"]
            pw_t = p["pw_table"]

            ap_r = p["ap_ramp"]
            ap_pr = p["ap_pathway_ramp"]
            pw_pr = p["pw_pathway_ramp"]
            pw_name = p["pw_name"]
            pw_type = p["pw_type"]
            pw_sid = p["pw_source_id"]
            pw_cat = p["pw_category"]

            for ck in self._chunks(ramp_ids, n=800):
                placeholders = ",".join(["?"] * len(ck))
                sql = f"""
                SELECT
                  ap.{ap_r} AS ramp_id,
                  pw.{pw_name} AS pathway_name,
                  {( "pw." + pw_type + " AS pathway_source" ) if pw_type else "NULL AS pathway_source"},
                  {( "pw." + pw_sid + " AS pathway_id" ) if pw_sid else "NULL AS pathway_id"},
                  {( "pw." + pw_cat + " AS pathway_category" ) if pw_cat else "NULL AS pathway_category"}
                FROM {ap_t} ap
                JOIN {pw_t} pw
                  ON pw.{pw_pr} = ap.{ap_pr}
                WHERE ap.{ap_r} IN ({placeholders});
                """
                rows = self._fetchall(sql, tuple(ck))
                for r in rows:
                    rid = str(r["ramp_id"])
                    if rid in out:
                        out[rid]["pathways"].append(
                            {
                                "name": (str(r["pathway_name"]) if r["pathway_name"] is not None else None),
                                "source": (str(r["pathway_source"]) if r["pathway_source"] is not None else None),
                                "id": (str(r["pathway_id"]) if r["pathway_id"] is not None else None),
                                "category": (str(r["pathway_category"]) if r["pathway_category"] is not None else None),
                            }
                        )
        if self.schema["synonyms"]:
            syn = self.schema["synonyms"]
            t = syn["table"]
            col_r = syn["ramp"]
            col_v = syn["val"]

            for ck in self._chunks(ramp_ids, n=800):
                placeholders = ",".join(["?"] * len(ck))
                sql = f"""
                SELECT {col_r} AS ramp_id, {col_v} AS synonym
                FROM {t}
                WHERE {col_r} IN ({placeholders});
                """
                rows = self._fetchall(sql, tuple(ck))
                for r in rows:
                    rid = str(r["ramp_id"])
                    if rid in out and r["synonym"] is not None:
                        s = str(r["synonym"]).strip()
                        if s:
                            out[rid]["synonyms"].append(s)
        if self.schema["classes"]:
            cl = self.schema["classes"]
            t = cl["table"]
            col_r = cl["ramp"]
            col_level = cl["level"]
            col_name = cl["name"]
            col_src = cl["source"]

            for ck in self._chunks(ramp_ids, n=800):
                placeholders = ",".join(["?"] * len(ck))
                sql = f"""
                SELECT
                  {col_r} AS ramp_id,
                  {(col_level + " AS level") if col_level else "NULL AS level"},
                  {col_name} AS class_name,
                  {(col_src + " AS class_source") if col_src else "NULL AS class_source"}
                FROM {t}
                WHERE {col_r} IN ({placeholders});
                """
                rows = self._fetchall(sql, tuple(ck))
                for r in rows:
                    rid = str(r["ramp_id"])
                    if rid in out:
                        out[rid]["classes"].append(
                            {
                                "level": (str(r["level"]) if r["level"] is not None else None),
                                "name": (str(r["class_name"]) if r["class_name"] is not None else None),
                                "source": (str(r["class_source"]) if r["class_source"] is not None else None),
                            }
                        )
        for rid in out:
            out[rid]["synonyms"] = sorted(set(out[rid]["synonyms"]))

        return out

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Query RaMP DB by m/z range (schema-robust) + REIMS lipid scoring/filtering")

    ap.add_argument(
        "--db",
        type=str,
        default=r"RaMP_SQLite_v3.0.7.sqlite\RaMP_SQLite_v3.0.7.sqlite",
        help="Path to RaMP SQLite DB.",
    )
    ap.add_argument("--mz_min", type=float, default=281.0)
    ap.add_argument("--mz_max", type=float, default=282.0)
    ap.add_argument("--mode", type=str, default="negative", choices=["positive", "negative"])
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--adducts", type=str, nargs="*", default=["[M-H]-"], help="Subset of adduct labels, e.g. [M+H]+ [M+Na]+")
    ap.add_argument("--out", type=str, default="ramp_mz_query.reims.json")
    ap.add_argument("--max_hits_per_adduct", type=int, default=5000)
    ap.add_argument("--keep_lipid_only", action="store_true", help="Keep only lipid-like hits (based on score/flags).")
    ap.add_argument("--min_score", type=float, default=0.0, help="Drop hits with reims_score < min_score.")
    ap.add_argument("--min_lipid_score", type=float, default=1.8, help="Threshold used by lipid_like decision.")
    ap.add_argument("--topk", type=int, default=None, help="Keep only top-K hits after sorting by reims_score.")

    args = ap.parse_args()

    with RampDB(db_path=args.db) as db:
        result = db.mz_range_to_candidates(
            mz_min=args.mz_min,
            mz_max=args.mz_max,
            mode=args.mode,
            ppm=args.ppm,
            adducts=args.adducts,
            max_hits_per_adduct=args.max_hits_per_adduct,
            keep_lipid_only=args.keep_lipid_only,
            min_score=args.min_score,
            min_lipid_score=args.min_lipid_score,
            topk=args.topk,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Wrote: {args.out}")
    print(f"DB: {result['query']['db_path']}")
    print(f"Unique ramp_ids: {result['summary']['unique_ramp_ids']}")
    print(f"Flat hits: {result['summary']['flat_hits_before_filter']} -> {result['summary']['flat_hits_after_filter']}")
    print(f"Lipid-like after filter: {result['summary']['lipid_like_after_filter']}")
    print(f"Hits per adduct: {result['summary']['hits_per_adduct']}")


if __name__ == "__main__":
    main()

