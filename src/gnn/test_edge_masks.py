import unittest
import numpy as np
import pandas as pd
from src.gnn.graph_building import build_comethylation_graph
from src.gnn.config import GraphConfig

class TestEdgeMasks(unittest.TestCase):
    def setUp(self):
        # 4 CpG sites
        self.annotations = pd.DataFrame({
            "cpg": ["cg0", "cg1", "cg2", "cg3"],
            "chrom": ["1", "2", "1", "3"],
            "pos": [100000, 200000, 150000, 300000], # cg0 & cg2 are same chrom, dist 50k
            "gene": ["GENE_A", "GENE_A;GENE_B", "GENE_C", "GENE_D"],
            "gene_first": ["GENE_A", "GENE_A", "GENE_C", "GENE_D"]
        })

    def test_functional_only(self):
        # r(0,1)=1.0, r(0,2)=0.0, r(0,3)=0.5, r(1,2)=0.0, r(1,3)=0.5, r(2,3)=0.0
        x = np.array([
            [1, 1, 0, 1],
            [2, 2, 1, 0],
            [3, 3, 0, 1],
            [4, 4, 1, 0],
            [5, 5, 0, 1]
        ], dtype=np.float32)
        
        conf = GraphConfig(edge_mode="functional_only", corr_threshold=0.7)
        edge_index, _, _, meta = build_comethylation_graph(x, self.annotations, config=conf)
        edges = set(zip(edge_index[0], edge_index[1]))
        
        # Only (0,1), (1,0), (2,3), (3,2) should be here
        self.assertEqual(meta["num_edges"], 4)
        self.assertIn((0,1), edges)
        self.assertIn((1,0), edges)

    def test_functional_chromosome(self):
        # cg0 & cg2 are same chrom
        x = np.array([
            [1, 0, 1, 0],
            [2, 1, 2, 1],
            [3, 0, 3, 0],
            [4, 1, 4, 1],
            [5, 0, 4.9, 0] # r(0,2) is high
        ], dtype=np.float32)
        # r(0,2) ≈ 1.0, r(0,1) ≈ 0, r(0,3) ≈ 0
        
        conf = GraphConfig(edge_mode="functional_chromosome", corr_threshold=0.9, same_chrom_corr_threshold=0.8)
        edge_index, _, _, meta = build_comethylation_graph(x, self.annotations, config=conf)
        edges = set(zip(edge_index[0], edge_index[1]))
        
        # (0,2) is same chrom and high corr
        self.assertIn((0,2), edges)
        # (1,3) is different chrom, even if corr was high it wouldn't be here if corr_threshold was higher
        
    def test_functional_gene(self):
        # cg0 & cg1 share GENE_A
        x = np.array([
            [1, 1.1, 0, 0],
            [2, 1.9, 0, 0],
            [3, 3.1, 0, 0],
            [4, 3.9, 0, 0],
            [5, 5.1, 0, 0]
        ], dtype=np.float32)
        # r(0,1) ≈ 1.0
        
        conf = GraphConfig(edge_mode="functional_gene", corr_threshold=0.95, same_gene_corr_threshold=0.8)
        edge_index, _, _, meta = build_comethylation_graph(x, self.annotations, config=conf)
        edges = set(zip(edge_index[0], edge_index[1]))
        
        self.assertIn((0,1), edges)

    def test_gene_chromosome_no_functional(self):
        # cg0 & cg1: same gene, r=1.0
        # cg0 & cg2: same chrom, r=1.0
        # cg1 & cg3: diff gene, diff chrom, r=1.0
        x = np.array([
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [3, 3, 3, 3],
            [4, 4, 4, 4],
            [5, 5, 5, 5]
        ], dtype=np.float32)
        
        conf = GraphConfig(edge_mode="gene_chromosome", same_chrom_corr_threshold=0.5, same_gene_corr_threshold=0.5)
        edge_index, _, _, meta = build_comethylation_graph(x, self.annotations, config=conf)
        edges = set(zip(edge_index[0], edge_index[1]))
        
        self.assertIn((0,1), edges) # same gene
        self.assertIn((0,2), edges) # same chrom
        self.assertNotIn((1,3), edges) # diff gene, diff chrom

    def test_multi_gene_support(self):
        # cg1 has GENE_A;GENE_B
        # cg4 has GENE_B
        ann = pd.concat([self.annotations, pd.DataFrame({
            "cpg": ["cg4"],
            "chrom": ["4"],
            "pos": [400000],
            "gene": ["GENE_B"],
            "gene_first": ["GENE_B"]
        })], ignore_index=True)
        
        x = np.array([
            [1, 1, 0, 0, 1],
            [2, 2, 0, 0, 2],
            [3, 3, 0, 0, 3],
            [4, 4, 0, 0, 4],
            [5, 5, 0, 0, 5]
        ], dtype=np.float32)
        
        conf = GraphConfig(edge_mode="functional_gene", same_gene_corr_threshold=0.5, corr_threshold=0.99)
        edge_index, _, _, meta = build_comethylation_graph(x, ann, config=conf)
        edges = set(zip(edge_index[0], edge_index[1]))
        
        self.assertIn((1,4), edges) # Connected via GENE_B

if __name__ == "__main__":
    unittest.main()
