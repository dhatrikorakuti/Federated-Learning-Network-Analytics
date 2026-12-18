import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from federated_learning import (
    DEFAULT_DATA_PATH,
    encode_features,
    load_dataset,
    partition_indices,
    predict_resource_allocation,
    run_training,
)


class FederatedLearningTests(unittest.TestCase):
    def test_dataset_units_are_normalized_and_split_data_is_partitionable(self) -> None:
        data = load_dataset(DEFAULT_DATA_PATH)
        self.assertEqual(len(data), 400)
        self.assertAlmostEqual(data.loc[1, "Required_Bandwidth"], 0.1)
        self.assertAlmostEqual(data.loc[5, "Allocated_Bandwidth"], 0.55)
        self.assertEqual(data["Application_Type"].nunique(), 11)

    def test_client_partitions_are_disjoint_and_cover_training_indices(self) -> None:
        indices = np.arange(320)
        clients = partition_indices(indices)
        self.assertEqual(len(clients), 3)
        self.assertEqual(sorted(len(client) for client in clients), [106, 107, 107])
        self.assertEqual(len(np.unique(np.concatenate(clients))), len(indices))
        self.assertEqual(set(np.concatenate(clients)), set(indices))

    def test_flower_training_and_shared_test_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as output:
            summary = run_training(
                DEFAULT_DATA_PATH,
                Path(output),
                rounds=2,
                local_epochs=2,
            )
            self.assertEqual(summary["training_rows"], 320)
            self.assertEqual(summary["test_rows"], 80)
            self.assertEqual(summary["client_count"], 3)
            self.assertEqual(sum(summary["client_rows"]), 320)
            self.assertEqual(set(summary["metrics"]), {"Centralized", "Federated"})
            for scores in summary["metrics"].values():
                self.assertEqual(set(scores), {"MAE", "RMSE", "R2"})
                self.assertTrue(all(np.isfinite(value) for value in scores.values()))

            model_path = Path(output) / "global_model.npz"
            with np.load(model_path, allow_pickle=False) as model:
                sample = load_dataset(DEFAULT_DATA_PATH).iloc[:1]
                transformed = encode_features(
                    sample, model["categories"].tolist()
                )
                prediction = transformed @ model["weights"][:-1] + model["weights"][-1]
                self.assertTrue(np.isfinite(prediction).all())
                percentage = predict_resource_allocation(
                    sample, model["weights"], model["categories"].tolist()
                )
                self.assertTrue(np.all((percentage >= 0.0) & (percentage <= 100.0)))

            saved_summary = json.loads(
                (Path(output) / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_summary["test_rows"], 80)
            self.assertEqual(len(read_predictions(Path(output))), 80)


def read_predictions(output: Path) -> list[dict[str, str]]:
    with (output / "predictions.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    unittest.main()
