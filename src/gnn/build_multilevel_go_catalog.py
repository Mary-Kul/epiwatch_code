import argparse
import json
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from goatools.anno.gaf_reader import GafReader
from goatools.obo_parser import GODag

from src.feature_sets import get_panel_3833
from src.gnn.catalogs import create_expert_catalog, save_expert_catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_dag_distances(godag: GODag, start_id: str) -> Dict[str, int]:
    """
    Compute shortest parent path distance from start_id to all ancestor GO terms.
    Distance to start_id itself is 0, direct parents are distance 1, etc.
    """
    distances = {start_id: 0}
    queue = deque([(start_id, 0)])

    while queue:
        curr_id, dist = queue.popleft()
        if curr_id not in godag:
            continue
        term = godag[curr_id]
        for parent in term.parents:
            parent_id = parent.id
            if parent_id not in distances or dist + 1 < distances[parent_id]:
                distances[parent_id] = dist + 1
                queue.append((parent_id, dist + 1))

    return distances


def filter_jaccard_redundancy(
    candidates: List[Dict],
    jaccard_threshold: float = 0.8,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Filter candidate GO terms for redundancy using Jaccard similarity of CpG indices.
    Returns (kept_terms, dropped_terms_audit).
    """
    kept: List[Dict] = []
    dropped_audit: List[Dict] = []

    # Sort candidates by cpg count ascending, depth descending
    sorted_candidates = sorted(
        candidates, key=lambda x: (x["n_cpgs"], -x.get("depth", 0))
    )

    for item in sorted_candidates:
        item_cpgs = set(item["cpg_indices"])
        is_redundant = False

        for kept_item in kept:
            kept_cpgs = set(kept_item["cpg_indices"])
            intersection = len(item_cpgs & kept_cpgs)
            union = len(item_cpgs | kept_cpgs)
            jaccard = intersection / union if union > 0 else 0.0

            if jaccard >= jaccard_threshold:
                is_redundant = True
                dropped_audit.append(
                    {
                        "go_id": item["go_id"],
                        "name": item["name"],
                        "n_cpgs": item["n_cpgs"],
                        "dropped_due_to": kept_item["go_id"],
                        "dropped_due_to_name": kept_item["name"],
                        "reason": f"Jaccard={jaccard:.3f} >= {jaccard_threshold}",
                    }
                )
                break

        if not is_redundant:
            kept.append(item)

    return kept, dropped_audit


def build_multilevel_go_catalog(
    artifacts_dir: Union[str, Path] = "/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833",
    go_dir: Optional[Union[str, Path]] = None,
    panel_path: str = "/workspace/data/CpG_sites_names.tsv",
    catalog_version: str = "go_bp_multilevel_panel3833_v1",
    output_dir: Optional[Union[str, Path]] = None,
    min_specific_cpgs: int = 30,
    max_specific_cpgs: int = 100,
    min_mid_cpgs: int = 100,
    max_mid_cpgs: int = 400,
    min_broad_cpgs: int = 400,
    max_broad_cpgs: int = 1000,
    target_specific_range: Tuple[int, int] = (30, 50),
    target_mid_range: Tuple[int, int] = (10, 20),
    target_broad_range: Tuple[int, int] = (4, 8),
    jaccard_threshold: float = 0.8,
) -> Path:
    """Build and save multilevel GO hierarchy catalog."""
    artifacts_dir = Path(artifacts_dir)
    go_dir = Path(go_dir) if go_dir else artifacts_dir / "go_experts"

    obo_path = go_dir / "go-basic.obo"
    gaf_path = go_dir / "goa_human.gaf"
    experts_json_path = go_dir / "go_experts.json"

    if not obo_path.exists() or not gaf_path.exists():
        raise FileNotFoundError(f"OBO or GAF missing in {go_dir}")
    if not experts_json_path.exists():
        raise FileNotFoundError(f"Missing {experts_json_path}")

    logger.info("Loading GO DAG and GAF annotations...")
    godag = GODag(str(obo_path))
    gaf_reader = GafReader(str(gaf_path))

    if Path(panel_path).exists():
        cpg_sites = get_panel_3833(panel_path)
    else:
        ann_path = artifacts_dir / "annotations.parquet"
        cpg_sites = pd.read_parquet(ann_path)["cpg"].tolist()

    ann_path = artifacts_dir / "annotations.parquet"
    if ann_path.exists():
        annotations = pd.read_parquet(ann_path)
        gene_raw = annotations["gene"].fillna("").astype(str).to_numpy()
        cpg_to_genes = [
            set(filter(None, [g.strip() for g in g_str.split(";")])) for g_str in gene_raw
        ]
    else:
        raise FileNotFoundError(f"Missing annotations file at {ann_path}")

    panel_genes = set().union(*cpg_to_genes)

    logger.info("Building gene to GO and GO to genes mappings...")
    gene_to_go = defaultdict(set)
    for rec in gaf_reader.associations:
        if rec.DB_Symbol in panel_genes and rec.NS == "BP" and rec.Evidence_Code != "ND":
            if rec.GO_ID in godag:
                ancestors = godag[rec.GO_ID].get_all_parents() | {rec.GO_ID}
                gene_to_go[rec.DB_Symbol].update(ancestors)

    go_to_genes = defaultdict(set)
    for gene, go_ids in gene_to_go.items():
        for go_id in go_ids:
            go_to_genes[go_id].add(gene)

    # Function to get term info
    def get_term_info(go_id: str) -> Optional[Dict]:
        if go_id not in godag or go_id == "GO:0008150":
            return None
        term = godag[go_id]
        if term.namespace != "biological_process":
            return None
        genes = go_to_genes.get(go_id, set())
        if not genes:
            return None
        cpg_indices = [
            i for i, c_genes in enumerate(cpg_to_genes) if c_genes & genes
        ]
        return {
            "go_id": go_id,
            "name": term.name,
            "n_genes": len(genes),
            "n_cpgs": len(cpg_indices),
            "depth": term.depth,
            "cpg_indices": cpg_indices,
            "genes": sorted(list(genes)),
        }

    audit: Dict[str, Union[Dict, List, str]] = {
        "relaxations": [],
        "dropped_terms": [],
    }

    # 1. SPECIFIC LEVEL
    logger.info("Loading specific terms from go_experts.json...")
    with open(experts_json_path, "r") as f:
        spec_raw = json.load(f)

    spec_candidates = []
    for item in spec_raw:
        go_id = item["go_id"]
        info = get_term_info(go_id)
        if info is not None:
            spec_candidates.append(info)

    if not spec_candidates:
        raise ValueError("Specific level has no valid candidate terms!")

    # Check specific bounds
    spec_in_range = [
        item for item in spec_candidates
        if min_specific_cpgs <= item["n_cpgs"] <= max_specific_cpgs
    ]
    if len(spec_in_range) < target_specific_range[0]:
        # Fallback: keep all spec candidates (e.g. up to 111 CpGs) to satisfy minimum specific count
        relaxation_msg = (
            f"Specific terms in [{min_specific_cpgs}, {max_specific_cpgs}] was {len(spec_in_range)}; "
            f"relaxed upper bound to keep {len(spec_candidates)} specific terms."
        )
        logger.warning(relaxation_msg)
        cast_relaxations = audit["relaxations"]
        if isinstance(cast_relaxations, list):
            cast_relaxations.append(relaxation_msg)
        spec_terms_pool = spec_candidates
    else:
        spec_terms_pool = spec_in_range

    specific_kept, spec_dropped = filter_jaccard_redundancy(
        spec_terms_pool, jaccard_threshold=jaccard_threshold
    )
    cast_dropped = audit["dropped_terms"]
    if isinstance(cast_dropped, list):
        cast_dropped.extend(spec_dropped)

    for item in specific_kept:
        item["level"] = "specific"

    logger.info("Final specific terms count: %d", len(specific_kept))

    # 2. MID LEVEL
    # Find ancestors of specific terms 2-3 edges away or matching mid CpG range
    specific_ids = {t["go_id"] for t in specific_kept}

    # Find mid candidates
    mid_candidate_ids = set()
    for spec_term in specific_kept:
        spec_id = spec_term["go_id"]
        dists = compute_dag_distances(godag, spec_id)
        for anc_id, d in dists.items():
            if anc_id not in specific_ids and anc_id != "GO:0008150":
                mid_candidate_ids.add(anc_id)

    mid_candidates = []
    for go_id in mid_candidate_ids:
        info = get_term_info(go_id)
        if info is not None:
            mid_candidates.append(info)

    # Filter mid candidates by CpG range
    mid_in_range = [
        item for item in mid_candidates
        if min_mid_cpgs <= item["n_cpgs"] <= max_mid_cpgs
    ]

    if len(mid_in_range) < target_mid_range[0]:
        # Relax bounds slightly
        relaxed_min = int(min_mid_cpgs * 0.8)
        relaxed_max = int(max_mid_cpgs * 1.25)
        mid_in_range = [
            item for item in mid_candidates
            if relaxed_min <= item["n_cpgs"] <= relaxed_max
        ]
        relaxation_msg = (
            f"Mid candidate terms scarce in [{min_mid_cpgs}, {max_mid_cpgs}]; "
            f"relaxed bounds to [{relaxed_min}, {relaxed_max}], found {len(mid_in_range)} candidates."
        )
        logger.warning(relaxation_msg)
        cast_relaxations = audit["relaxations"]
        if isinstance(cast_relaxations, list):
            cast_relaxations.append(relaxation_msg)

    mid_kept, mid_dropped = filter_jaccard_redundancy(
        mid_in_range, jaccard_threshold=jaccard_threshold
    )
    cast_dropped = audit["dropped_terms"]
    if isinstance(cast_dropped, list):
        cast_dropped.extend(mid_dropped)

    # Sort mid terms by coverage and depth, select target_mid_range
    mid_kept = sorted(mid_kept, key=lambda x: (-x["n_cpgs"], x["depth"]))
    if len(mid_kept) > target_mid_range[1]:
        mid_kept = mid_kept[: target_mid_range[1]]

    for item in mid_kept:
        item["level"] = "mid"

    logger.info("Final mid terms count: %d", len(mid_kept))

    # 3. BROAD LEVEL
    mid_ids = {t["go_id"] for t in mid_kept}
    spec_and_mid_ids = specific_ids | mid_ids

    broad_candidate_ids = set()
    for term in mid_kept + specific_kept:
        dists = compute_dag_distances(godag, term["go_id"])
        for anc_id in dists.keys():
            if anc_id not in spec_and_mid_ids and anc_id != "GO:0008150":
                broad_candidate_ids.add(anc_id)

    broad_candidates = []
    for go_id in broad_candidate_ids:
        info = get_term_info(go_id)
        if info is not None:
            broad_candidates.append(info)

    broad_in_range = [
        item for item in broad_candidates
        if min_broad_cpgs <= item["n_cpgs"] <= max_broad_cpgs
    ]

    if len(broad_in_range) < target_broad_range[0]:
        relaxed_min = int(min_broad_cpgs * 0.75)
        relaxed_max = int(max_broad_cpgs * 1.5)
        broad_in_range = [
            item for item in broad_candidates
            if relaxed_min <= item["n_cpgs"] <= relaxed_max
        ]
        relaxation_msg = (
            f"Broad candidate terms scarce in [{min_broad_cpgs}, {max_broad_cpgs}]; "
            f"relaxed bounds to [{relaxed_min}, {relaxed_max}], found {len(broad_in_range)} candidates."
        )
        logger.warning(relaxation_msg)
        cast_relaxations = audit["relaxations"]
        if isinstance(cast_relaxations, list):
            cast_relaxations.append(relaxation_msg)

    broad_kept, broad_dropped = filter_jaccard_redundancy(
        broad_in_range, jaccard_threshold=jaccard_threshold
    )
    cast_dropped = audit["dropped_terms"]
    if isinstance(cast_dropped, list):
        cast_dropped.extend(broad_dropped)

    broad_kept = sorted(broad_kept, key=lambda x: (-x["n_cpgs"], x["depth"]))
    if len(broad_kept) > target_broad_range[1]:
        broad_kept = broad_kept[: target_broad_range[1]]

    for item in broad_kept:
        item["level"] = "broad"

    logger.info("Final broad terms count: %d", len(broad_kept))

    # 4. BUILD PARENT EDGES
    parent_edges: List[Dict] = []

    # Specific -> Mid
    mid_lookup = {t["go_id"]: t for t in mid_kept}
    for spec_t in specific_kept:
        spec_id = spec_t["go_id"]
        dists = compute_dag_distances(godag, spec_id)
        candidate_parents = []
        for mid_id in mid_lookup.keys():
            if mid_id in dists:
                dist = dists[mid_id]
                if dist >= 1:
                    candidate_parents.append((mid_id, dist))

        # Sort candidate parents by distance (prefer 2-3 edges), then size
        candidate_parents.sort(
            key=lambda x: (
                0 if 2 <= x[1] <= 3 else (1 if x[1] == 1 else x[1]),
                mid_lookup[x[0]]["n_cpgs"],
            )
        )
        # Select max 2 parents
        selected_parents = candidate_parents[:2]
        for p_id, d in selected_parents:
            parent_edges.append(
                {
                    "child_id": spec_id,
                    "parent_id": p_id,
                    "child_level": "specific",
                    "parent_level": "mid",
                    "distance": d,
                }
            )

    # Mid -> Broad
    broad_lookup = {t["go_id"]: t for t in broad_kept}
    for mid_t in mid_kept:
        mid_id = mid_t["go_id"]
        dists = compute_dag_distances(godag, mid_id)
        candidate_parents = []
        for broad_id in broad_lookup.keys():
            if broad_id in dists:
                dist = dists[broad_id]
                if dist >= 1:
                    candidate_parents.append((broad_id, dist))

        candidate_parents.sort(key=lambda x: (x[1], broad_lookup[x[0]]["n_cpgs"]))
        selected_parents = candidate_parents[:2]
        for p_id, d in selected_parents:
            parent_edges.append(
                {
                    "child_id": mid_id,
                    "parent_id": p_id,
                    "child_level": "mid",
                    "parent_level": "broad",
                    "distance": d,
                }
            )

    # 5. CONSTRUCT FLATTENED EXPERT CATALOG
    all_terms = specific_kept + mid_kept + broad_kept
    num_experts = len(all_terms)
    num_cpgs = len(cpg_sites)

    expert_ids = [t["go_id"] for t in all_terms]
    expert_names = [t["name"] for t in all_terms]

    membership_bool = np.zeros((num_experts, num_cpgs), dtype=bool)
    for i, t in enumerate(all_terms):
        for cpg_idx in t["cpg_indices"]:
            membership_bool[i, cpg_idx] = True

    audit["counts"] = {
        "specific": len(specific_kept),
        "mid": len(mid_kept),
        "broad": len(broad_kept),
        "total_experts": num_experts,
        "num_parent_edges": len(parent_edges),
    }

    catalog_metadata = {
        "audit": audit,
        "levels": {
            "specific": [t["go_id"] for t in specific_kept],
            "mid": [t["go_id"] for t in mid_kept],
            "broad": [t["go_id"] for t in broad_kept],
        },
    }

    catalog = create_expert_catalog(
        catalog_type="go_biological_process_multilevel",
        catalog_version=catalog_version,
        cpg_sites=cpg_sites,
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership_bool=membership_bool,
        metadata=catalog_metadata,
    )

    if output_dir is None:
        output_dir = artifacts_dir / "catalogs" / "go_multilevel" / catalog_version

    output_dir = Path(output_dir)
    save_expert_catalog(catalog, output_dir)

    # Save terms.json and parent_edges.json
    with open(output_dir / "terms.json", "w") as f:
        json.dump(all_terms, f, indent=2)

    with open(output_dir / "parent_edges.json", "w") as f:
        json.dump(parent_edges, f, indent=2)

    logger.info("Successfully exported multilevel catalog to %s", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Build multilevel GO hierarchy catalog.")
    parser.add_argument(
        "--artifacts-dir",
        default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833",
        help="Path to panel artifacts directory",
    )
    parser.add_argument(
        "--go-dir",
        default=None,
        help="Path to go_experts directory containing obo/gaf/go_experts.json",
    )
    parser.add_argument(
        "--panel-path",
        default="/workspace/data/CpG_sites_names.tsv",
        help="Path to panel CpG site names TSV",
    )
    parser.add_argument(
        "--catalog-version",
        default="go_bp_multilevel_panel3833_v1",
        help="Version name of the catalog",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Explicit output directory path",
    )
    parser.add_argument("--min-specific-cpgs", type=int, default=30)
    parser.add_argument("--max-specific-cpgs", type=int, default=100)
    parser.add_argument("--min-mid-cpgs", type=int, default=100)
    parser.add_argument("--max-mid-cpgs", type=int, default=400)
    parser.add_argument("--min-broad-cpgs", type=int, default=400)
    parser.add_argument("--max-broad-cpgs", type=int, default=1000)
    parser.add_argument("--jaccard-threshold", type=float, default=0.8)

    args = parser.parse_args()
    build_multilevel_go_catalog(
        artifacts_dir=args.artifacts_dir,
        go_dir=args.go_dir,
        panel_path=args.panel_path,
        catalog_version=args.catalog_version,
        output_dir=args.output_dir,
        min_specific_cpgs=args.min_specific_cpgs,
        max_specific_cpgs=args.max_specific_cpgs,
        min_mid_cpgs=args.min_mid_cpgs,
        max_mid_cpgs=args.max_mid_cpgs,
        min_broad_cpgs=args.min_broad_cpgs,
        max_broad_cpgs=args.max_broad_cpgs,
        jaccard_threshold=args.jaccard_threshold,
    )


if __name__ == "__main__":
    main()
