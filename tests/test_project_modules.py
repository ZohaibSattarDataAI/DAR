"""Unit tests for reusable DAR components."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.adaptive_regression import SeriesModel
from src.feature_engineering import identify_temporal_features
from src.gnn_model import GraphSAGE
from src.graph_builder import build_series_graph
from src.pattern_memory import PatternMemory, build_pattern_priors
from src.preprocessing import make_chrono_split
from src.q_learning_controller import QLearningController


class ProjectModuleTests(unittest.TestCase):
    def test_chronological_split_and_temporal_feature_detection(self):
        frame = pd.DataFrame({"series_id": ["a"] * 10, "date": pd.date_range("2025-01-01", periods=10)})
        split = make_chrono_split(frame, 0.6, 0.2)
        self.assertEqual(split["split"].value_counts().to_dict(), {"train": 6, "val": 2, "test": 2})
        self.assertEqual(identify_temporal_features(["sales_lag_1", "sales_roll_mean_7", "store_id"]),
                         ["sales_lag_1", "sales_roll_mean_7"])

    def test_hybrid_graph_construction(self):
        frame = pd.DataFrame({"series_id": ["a", "a", "b", "b"],
                              "pattern_type": ["x", "x", "y", "y"],
                              "date": list(pd.date_range("2025-01-01", periods=2)) * 2,
                              "sales_units": [1, 2, 3, 4]})
        graph = build_series_graph(frame, np.array([[1, 0], [1, 1], [0, 1], [1, 2]], dtype=float), 1)
        self.assertEqual(graph["node_features"].shape, (2, 2))
        self.assertEqual(graph["node_labels"].shape, (2,))
        self.assertEqual(graph["edge_index"].shape[0], 2)
        self.assertTrue(np.all(np.isin(graph["edge_index"], [0, 1])))

    def test_q_learning_action_selection_and_update(self):
        agent = QLearningController(seed=7)
        agent.q_table[4] = [0, 0, 0, 0, 0, 3, 1]
        self.assertEqual(agent.select_action(4), 5)
        agent.update(4, 0, 1.0, 4)
        self.assertGreater(agent.q_table[4, 0], 0)

    def test_pattern_memory_priors_and_lookup(self):
        train = pd.DataFrame({"series_id": ["a", "a", "b", "b"], "pattern_type": ["p", "p", "p", "p"]})
        theta = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
        by_series, confidence = build_pattern_priors(train, theta, {"pattern_conf": {"a": 0.8, "b": 0.4}})
        memory = PatternMemory(by_series, confidence)
        np.testing.assert_allclose(memory.prior_for("a"), [2.0, 3.0])
        self.assertEqual(memory.confidence_for("b"), 0.4)

    def test_adaptive_prediction_and_update(self):
        model = SeriesModel(theta=np.zeros(3), P=np.eye(3) * 100)
        before = model.predict(np.array([1.0, 2.0]))
        model.update_coefficients(np.array([1.0, 2.0]), 8.0)
        after = model.predict(np.array([1.0, 2.0]))
        self.assertEqual(before, 0.0)
        self.assertGreater(after, before)

    def test_graph_model_state_save_load(self):
        model = GraphSAGE(in_dim=3, hid_dim=4, emb_dim=2, n_classes=2)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "gnn_state.pt"
            torch.save(model.state_dict(), checkpoint)
            restored = GraphSAGE(in_dim=3, hid_dim=4, emb_dim=2, n_classes=2)
            restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            for left, right in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(left, right)


if __name__ == "__main__":
    unittest.main()
