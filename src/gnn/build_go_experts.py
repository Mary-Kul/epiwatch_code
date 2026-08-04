import argparse
import json
import logging
import os
import shutil
import urllib.request
import gzip
from pathlib import Path
from collections import defaultdict
from typing import Union

import numpy as np
import pandas as pd
from goatools.obo_parser import GODag
from goatools.anno.gaf_reader import GafReader

from src.gnn.catalogs import create_expert_catalog, save_expert_catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def download_resources(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    obo_path = output_dir / "go-basic.obo"
    gaf_path = output_dir / "goa_human.gaf"

    opener = urllib.request.build_opener()
    opener.addheaders = [("User-agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)

    if not obo_path.exists():
        logger.info("Downloading go-basic.obo...")
        urllib.request.urlretrieve("http://current.geneontology.org/ontology/go-basic.obo", str(obo_path))

    if not gaf_path.exists():
        logger.info("Downloading goa_human.gaf...")
        urllib.request.urlretrieve("http://current.geneontology.org/annotations/goa_human.gaf.gz", str(gaf_path) + ".gz")
        with gzip.open(str(gaf_path) + ".gz", "rb") as f_in:
            with open(gaf_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        os.remove(str(gaf_path) + ".gz")

    return obo_path, gaf_path


def export_versioned_catalog(
    artifacts_dir: Union[str, Path],
    catalog_version: str = "go_bp_panel3833_v1",
    panel_path: str = "/workspace/data/CpG_sites_names.tsv",
) -> Path:
    """Export versioned ExpertCatalog from go_experts artifacts without unassigned expert row."""
    artifacts_dir = Path(artifacts_dir)
    go_dir = artifacts_dir / "go_experts"
    experts_json_path = go_dir / "go_experts.json"

    if not experts_json_path.exists():
        raise FileNotFoundError(f"Missing {experts_json_path}. Run build_go_experts first.")

    with open(experts_json_path, "r") as f:
        experts_data = json.load(f)

    if Path(panel_path).exists():
        cpg_sites = pd.read_csv(panel_path, sep="\t")["CpG"].tolist()
    else:
        ann_path = artifacts_dir / "annotations.parquet"
        cpg_sites = pd.read_parquet(ann_path)["cpg"].tolist()

    num_cpgs = len(cpg_sites)
    num_experts = len(experts_data)

    expert_ids = [exp["go_id"] for exp in experts_data]
    expert_names = [exp["name"] for exp in experts_data]

    membership_bool = np.zeros((num_experts, num_cpgs), dtype=bool)
    for i, exp in enumerate(experts_data):
        for cpg_idx in exp["cpg_indices"]:
            membership_bool[i, cpg_idx] = True

    audit = {}
    if (go_dir / "dropped_terms.json").exists():
        with open(go_dir / "dropped_terms.json") as f:
            audit["dropped_terms"] = json.load(f)
    if (go_dir / "multi_assignment_audit.json").exists():
        with open(go_dir / "multi_assignment_audit.json") as f:
            audit["multi_assignment_audit"] = json.load(f)

    catalog = create_expert_catalog(
        catalog_type="go_biological_process",
        catalog_version=catalog_version,
        cpg_sites=cpg_sites,
        expert_ids=expert_ids,
        expert_names=expert_names,
        membership_bool=membership_bool,
        metadata={"audit": audit},
    )

    catalog_dir = artifacts_dir / "catalogs" / "go" / catalog_version
    save_expert_catalog(catalog, catalog_dir)
    logger.info("Successfully exported versioned catalog to %s", catalog_dir)
    return catalog_dir


def build_go_experts(args):
    artifacts_dir = Path(args.artifacts_dir)
    go_dir = artifacts_dir / "go_experts"
    go_dir.mkdir(parents=True, exist_ok=True)

    obo_path, gaf_path = download_resources(go_dir)

    logger.info("Loading GO DAG...")
    godag = GODag(str(obo_path))

    logger.info("Loading GAF annotations...")
    gaf_reader = GafReader(str(gaf_path))

    ann_path = artifacts_dir / "annotations.parquet"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotations not found at {ann_path}. Run preprocess or edge ablation first.")
    annotations = pd.read_parquet(ann_path)

    gene_raw = annotations["gene"].fillna("").astype(str).to_numpy()
    cpg_to_genes = [set(filter(None, [g.strip() for g in g_str.split(";")])) for g_str in gene_raw]
    panel_genes = set().union(*cpg_to_genes)
    logger.info("Found %d unique genes in panel", len(panel_genes))

    gene_to_go = defaultdict(set)
    for rec in gaf_reader.associations:
        if rec.DB_Symbol in panel_genes:
            if rec.NS == "BP" and rec.Evidence_Code != "ND":
                if rec.GO_ID in godag:
                    ancestors = godag[rec.GO_ID].get_all_parents() | {rec.GO_ID}
                    gene_to_go[rec.DB_Symbol].update(ancestors)

    go_to_genes = defaultdict(set)
    for gene, go_ids in gene_to_go.items():
        for go_id in go_ids:
            go_to_genes[go_id].add(gene)

    term_stats = []
    for go_id, genes in go_to_genes.items():
        if go_id not in godag:
            continue
        term = godag[go_id]
        if term.namespace != "biological_process":
            continue

        n_genes = len(genes)
        relevant_cpg_indices = [i for i, c_genes in enumerate(cpg_to_genes) if c_genes & genes]
        n_cpgs = len(relevant_cpg_indices)

        term_stats.append(
            {
                "go_id": go_id,
                "name": term.name,
                "n_genes_panel": n_genes,
                "n_cpgs_panel": n_cpgs,
                "depth": term.depth,
                "genes": sorted(list(genes)),
                "cpg_indices": relevant_cpg_indices,
            }
        )

    df_stats = pd.DataFrame(term_stats)
    logger.info("Calculated stats for %d BP terms", len(df_stats))

    MIN_GENES = args.min_genes
    MAX_GENES = args.max_genes
    MIN_CPGS = args.min_cpgs
    MAX_CPGS = args.max_cpgs

    candidates = df_stats[
        (df_stats["n_genes_panel"] >= MIN_GENES)
        & (df_stats["n_genes_panel"] <= MAX_GENES)
        & (df_stats["n_cpgs_panel"] >= MIN_CPGS)
        & (df_stats["n_cpgs_panel"] <= MAX_CPGS)
    ].copy()

    logger.info("Found %d candidates within power thresholds", len(candidates))

    candidates = candidates.sort_values(by=["n_genes_panel", "depth"], ascending=[True, False])
    keep_indices = []
    dropped_audit = []

    for idx, row in candidates.iterrows():
        is_redundant = False
        row_genes = set(row["genes"])
        for kept_idx in keep_indices:
            kept_row = candidates.loc[kept_idx]
            kept_genes = set(kept_row["genes"])
            intersection = row_genes & kept_genes
            union = row_genes | kept_genes
            jaccard = len(intersection) / len(union)
            containment = len(intersection) / min(len(row_genes), len(kept_genes))

            if jaccard >= 0.75 or containment >= 0.90:
                is_redundant = True
                dropped_audit.append(
                    {
                        "go_id": row["go_id"],
                        "name": row["name"],
                        "dropped_due_to": kept_row["go_id"],
                        "reason": f"Jaccard={jaccard:.2f}, Containment={containment:.2f}",
                    }
                )
                break
        if not is_redundant:
            keep_indices.append(idx)

    experts = candidates.loc[keep_indices].copy()
    logger.info("After redundancy filter: %d experts", len(experts))

    gene_to_experts = defaultdict(list)
    for _, row in experts.iterrows():
        for gene in row["genes"]:
            gene_to_experts[gene].append(
                {"go_id": row["go_id"], "n_genes": row["n_genes_panel"], "depth": row["depth"]}
            )

    final_membership = []
    multi_assignment_audit = {"total_genes": len(gene_to_experts), "genes_with_gt_3": 0}

    for gene, assignments in gene_to_experts.items():
        if len(assignments) > 3:
            multi_assignment_audit["genes_with_gt_3"] += 1
            sorted_assignments = sorted(assignments, key=lambda x: (x["n_genes"], -x["depth"]))
            assignments = sorted_assignments[:3]

        for ass in assignments:
            final_membership.append((gene, ass["go_id"]))

    df_membership = pd.DataFrame(final_membership, columns=["gene", "go_id"])

    final_experts_list = []
    for go_id in experts["go_id"]:
        term_genes = set(df_membership[df_membership["go_id"] == go_id]["gene"])
        relevant_cpg_indices = [i for i, c_genes in enumerate(cpg_to_genes) if c_genes & term_genes]

        if len(term_genes) >= MIN_GENES and len(relevant_cpg_indices) >= MIN_CPGS:
            final_experts_list.append(
                {
                    "go_id": go_id,
                    "name": godag[go_id].name,
                    "n_genes": len(term_genes),
                    "n_cpgs": len(relevant_cpg_indices),
                    "depth": godag[go_id].depth,
                    "genes": sorted(list(term_genes)),
                    "cpg_indices": relevant_cpg_indices,
                }
            )

    final_experts = pd.DataFrame(final_experts_list)
    logger.info("Final set: %d experts", len(final_experts))

    # Save legacy artifacts
    final_experts.to_json(go_dir / "go_experts.json", orient="records", indent=2)

    num_cpgs = len(annotations)
    membership_matrix = np.zeros((len(final_experts), num_cpgs), dtype=np.float32)
    for i, row in final_experts.iterrows():
        for cpg_idx in row["cpg_indices"]:
            membership_matrix[i, cpg_idx] = 1.0

    row_sums = membership_matrix.sum(axis=1, keepdims=True)
    membership_matrix = np.divide(
        membership_matrix, row_sums, out=np.zeros_like(membership_matrix), where=row_sums != 0
    )

    np.savez_compressed(go_dir / "cpg_go_membership.npz", matrix=membership_matrix)

    covered_cpgs = set().union(*[set(row["cpg_indices"]) for _, row in final_experts.iterrows()])
    unassigned_indices = sorted(list(set(range(num_cpgs)) - covered_cpgs))

    group_names = final_experts["name"].tolist() + ["unassigned"]
    with open(go_dir / "group_names.json", "w") as f:
        json.dump(group_names, f, indent=2)

    with open(go_dir / "dropped_terms.json", "w") as f:
        json.dump(dropped_audit, f, indent=2)
    with open(go_dir / "multi_assignment_audit.json", "w") as f:
        json.dump(multi_assignment_audit, f, indent=2)

    md_content = f"# GO Experts for panel3833\n\n"
    md_content += "## Build info\n"
    md_content += f"- Thresholds: genes {MIN_GENES}-{MAX_GENES}, cpgs {MIN_CPGS}-{MAX_CPGS}\n"
    md_content += f"- Final experts count: {len(final_experts)}\n"
    md_content += f"- Total CpG covered: {len(covered_cpgs)} / {num_cpgs} ({100*len(covered_cpgs)/num_cpgs:.1f}%)\n\n"

    md_content += "## Final experts\n"
    md_content += "| # | GO ID | Name | Genes | CpGs | Depth |\n"
    md_content += "|---|---|---|---|---|---|\n"
    for i, row in final_experts.iterrows():
        md_content += f"| {i} | {row['go_id']} | {row['name']} | {row['n_genes']} | {row['n_cpgs']} | {row['depth']} |\n"

    md_content += "\n## Unassigned\n"
    md_content += f"- Count: {len(unassigned_indices)}\n"

    with open(go_dir / "go_experts.md", "w") as f:
        f.write(md_content)

    instructions_dir = Path("/workspace/epiwatch_code/src/gnn/instructions")
    instructions_dir.mkdir(parents=True, exist_ok=True)
    with open(instructions_dir / "go_experts.md", "w") as f:
        f.write(md_content)

    logger.info("GO experts artifacts saved to %s", go_dir)

    # Export versioned catalog
    export_versioned_catalog(artifacts_dir, catalog_version=args.catalog_version, panel_path=args.panel_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default="/workspace/epiwatch_code/artifacts/gnn_computage_train/panel3833")
    parser.add_argument("--panel-path", default="/workspace/data/CpG_sites_names.tsv")
    parser.add_argument("--catalog-version", default="go_bp_panel3833_v1")
    parser.add_argument("--export-only", action="store_true", help="Only export catalog from existing go_experts directory.")
    parser.add_argument("--min-genes", type=int, default=50)
    parser.add_argument("--max-genes", type=int, default=500)
    parser.add_argument("--min-cpgs", type=int, default=30)
    parser.add_argument("--max-cpgs", type=int, default=700)

    args = parser.parse_args()
    if args.export_only:
        export_versioned_catalog(args.artifacts_dir, catalog_version=args.catalog_version, panel_path=args.panel_path)
    else:
        build_go_experts(args)
