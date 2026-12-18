"""Preprocessing, centralized training, and Flower FedAvg for the 5G dataset."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

import flwr as fl
import numpy as np
import pandas as pd
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "Quality of Service 5G.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "artifacts"
CLIENT_COUNT = 3
RANDOM_STATE = 42
APPLICATION_COLUMN = "Application_Type"
FEATURE_COLUMNS = (
    APPLICATION_COLUMN,
    "Signal_Strength",
    "Latency",
    "Required_Bandwidth",
    "Allocated_Bandwidth",
)
TARGET_COLUMN = "Resource_Allocation"
FEATURE_SCALE = np.log1p(20.0)
LEARNING_RATE = 0.12
L2_PENALTY = 0.0005
BATCH_SIZE = 32


def _parse_quantity(value: Any, column: str) -> float:
    match = re.fullmatch(
        r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([A-Za-z%]*)\s*",
        str(value),
    )
    if match is None:
        raise ValueError(f"Invalid value {value!r} in {column}.")

    number = float(match.group(1))
    unit = match.group(2).lower()
    if column in ("Required_Bandwidth", "Allocated_Bandwidth"):
        if unit not in ("mbps", "kbps"):
            raise ValueError(f"Expected Mbps or Kbps in {column}, got {value!r}.")
        return number / 1000.0 if unit == "kbps" else number

    expected_units = {
        "Signal_Strength": "dbm",
        "Latency": "ms",
        TARGET_COLUMN: "%",
    }
    expected = expected_units[column]
    if unit != expected:
        raise ValueError(f"Expected {expected} in {column}, got {value!r}.")
    return number


def load_dataset(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load, validate, and convert the source CSV into canonical numeric units."""
    data = pd.read_csv(data_path)
    required = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    for column in data.columns:
        data[column] = data[column].replace(r"^\s*$", np.nan, regex=True)
    data = data.dropna(subset=list(required)).drop_duplicates().copy()
    if data.empty:
        raise ValueError("The dataset has no valid rows after cleaning.")
    data = data.loc[:, list(FEATURE_COLUMNS) + [TARGET_COLUMN]].copy()

    data[APPLICATION_COLUMN] = data[APPLICATION_COLUMN].astype(str).str.strip()
    if (data[APPLICATION_COLUMN] == "").any():
        raise ValueError("Application_Type contains an empty category.")

    for column in (
        "Signal_Strength",
        "Latency",
        "Required_Bandwidth",
        "Allocated_Bandwidth",
        TARGET_COLUMN,
    ):
        data[column] = data[column].map(lambda value: _parse_quantity(value, column))

    nonnegative_columns = ("Latency", "Required_Bandwidth", "Allocated_Bandwidth")
    for column in nonnegative_columns:
        if (data[column] < 0).any():
            raise ValueError(f"{column} cannot be negative.")
    if not data[TARGET_COLUMN].between(0.0, 100.0).all():
        raise ValueError("Resource_Allocation must be between 0 and 100 percent.")

    return data.reset_index(drop=True)


def encode_features(
    frame: pd.DataFrame, categories: list[str] | tuple[str, ...]
) -> np.ndarray:
    """Encode categorical application type and scale network measurements."""
    category_values = frame[APPLICATION_COLUMN].astype(str).to_numpy()
    category_features = np.column_stack(
        [category_values == category for category in categories]
    ).astype(np.float64)
    numeric_features = np.column_stack(
        (
            frame["Signal_Strength"].to_numpy(dtype=np.float64) / 140.0,
            frame["Latency"].to_numpy(dtype=np.float64) / 150.0,
            np.log1p(frame["Required_Bandwidth"].to_numpy(dtype=np.float64))
            / FEATURE_SCALE,
            np.log1p(frame["Allocated_Bandwidth"].to_numpy(dtype=np.float64))
            / FEATURE_SCALE,
        )
    )
    return np.column_stack((category_features, numeric_features))


def partition_indices(
    indices: np.ndarray, client_count: int = CLIENT_COUNT, seed: int = RANDOM_STATE
) -> list[np.ndarray]:
    if client_count < 1:
        raise ValueError("client_count must be at least one.")
    if len(indices) < client_count:
        raise ValueError("There must be at least one training row per client.")
    shuffled = np.random.default_rng(seed).permutation(indices)
    return [part for part in np.array_split(shuffled, client_count)]


def _train_epochs(
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    epochs: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    updated = weights.astype(np.float64, copy=True)
    for _ in range(epochs):
        order = rng.permutation(len(targets))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            batch_features = features[batch]
            errors = batch_features @ updated[:-1] + updated[-1] - targets[batch]
            gradient = np.empty_like(updated)
            gradient[:-1] = (
                batch_features.T @ errors / len(batch) + L2_PENALTY * updated[:-1]
            )
            gradient[-1] = errors.mean()
            updated -= LEARNING_RATE * gradient
    return updated


def _score(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(targets, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(targets, predictions))),
        "R2": float(r2_score(targets, predictions)),
    }


def _predict(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.clip(features @ weights[:-1] + weights[-1], 0.0, 1.0)


def predict_resource_allocation(
    frame: pd.DataFrame, weights: np.ndarray, categories: list[str] | tuple[str, ...]
) -> np.ndarray:
    return _predict(encode_features(frame, categories), weights) * 100.0


def _aggregate_fit_metrics(
    results: list[tuple[int, dict[str, Any]]],
) -> dict[str, float]:
    example_count = sum(count for count, _ in results)
    if example_count == 0:
        raise ValueError("Flower returned no client training examples.")
    training_mse = sum(
        count * float(metrics["training_mse"]) for count, metrics in results
    ) / example_count
    return {"training_mse": training_mse}


class _LinearRegressionClient(fl.client.NumPyClient):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        local_epochs: int,
        seed: int,
    ) -> None:
        self.features = features
        self.targets = targets
        self.local_epochs = local_epochs
        self.seed = seed
        self.parameter_count = features.shape[1] + 1

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        return [np.zeros(self.parameter_count, dtype=np.float64)]

    def fit(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[list[np.ndarray], int, dict[str, float]]:
        initial = parameters[0]
        updated = _train_epochs(
            self.features,
            self.targets,
            initial,
            self.local_epochs,
            self.seed,
        )
        training_error = self.features @ updated[:-1] + updated[-1] - self.targets
        return (
            [updated],
            len(self.targets),
            {"training_mse": float(np.mean(training_error**2))},
        )

    def evaluate(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[float, int, dict[str, float]]:
        errors = self.features @ parameters[0][:-1] + parameters[0][-1] - self.targets
        return float(np.mean(errors**2)), len(self.targets), {}


class _RecordingFedAvg(FedAvg):
    def __init__(self, initial_weights: np.ndarray) -> None:
        self.final_weights = initial_weights.copy()
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=CLIENT_COUNT,
            min_available_clients=CLIENT_COUNT,
            fit_metrics_aggregation_fn=_aggregate_fit_metrics,
            initial_parameters=ndarrays_to_parameters([initial_weights]),
        )

    def aggregate_fit(self, server_round: int, results: list[Any], failures: list[Any]):
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated[0] is not None:
            self.final_weights = parameters_to_ndarrays(aggregated[0])[0]
        return aggregated


def _free_local_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{listener.getsockname()[1]}"


def _run_flower_server(
    address: str,
    rounds: int,
    initial_weights: np.ndarray,
    result_queue: Any,
) -> None:
    strategy = _RecordingFedAvg(initial_weights)
    try:
        start_server(
            server_address=address,
            config=ServerConfig(num_rounds=rounds, round_timeout=120),
            strategy=strategy,
        )
    except Exception as error:
        result_queue.put((False, f"{type(error).__name__}: {error}"))
        raise
    result_queue.put((True, strategy.final_weights))


def _wait_for_server(
    address: str, server_process: mp.Process
) -> None:
    host, port = address.rsplit(":", 1)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if not server_process.is_alive():
            raise RuntimeError(
                f"Flower server exited before clients connected "
                f"(exit code {server_process.exitcode})."
            )
        try:
            with socket.create_connection((host, int(port)), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("Timed out while waiting for the local Flower server.")


def _train_federated(
    training_features: np.ndarray,
    training_targets: np.ndarray,
    rounds: int,
    local_epochs: int,
) -> tuple[np.ndarray, list[int]]:
    if rounds < 1 or local_epochs < 1:
        raise ValueError("rounds and local_epochs must both be at least one.")

    client_parts = partition_indices(np.arange(len(training_targets)))
    client_sizes = [len(part) for part in client_parts]
    address = _free_local_address()
    process_context = mp.get_context("spawn")
    result_queue = process_context.Queue()
    server_process = process_context.Process(
        target=_run_flower_server,
        args=(
            address,
            rounds,
            np.zeros(training_features.shape[1] + 1, dtype=np.float64),
            result_queue,
        ),
        daemon=True,
    )
    server_process.start()
    try:
        _wait_for_server(address, server_process)

        client_errors: list[Exception] = []
        client_threads = []
        for client_id, part in enumerate(client_parts):
            client = _LinearRegressionClient(
                training_features[part],
                training_targets[part],
                local_epochs,
                RANDOM_STATE + client_id,
            )

            def run_client(client_instance: _LinearRegressionClient = client) -> None:
                try:
                    fl.client.start_client(
                        server_address=address,
                        client=client_instance.to_client(),
                        max_retries=5,
                        max_wait_time=30,
                    )
                except Exception as error:
                    client_errors.append(error)

            thread = threading.Thread(target=run_client, daemon=True)
            client_threads.append(thread)
            thread.start()

        for thread in client_threads:
            thread.join(timeout=150)
        if any(thread.is_alive() for thread in client_threads):
            raise TimeoutError("A Flower client did not finish within 150 seconds.")
        if client_errors:
            raise RuntimeError("A Flower client failed during training.") from client_errors[0]
        server_process.join(timeout=150)
        if server_process.is_alive():
            raise TimeoutError("The Flower server did not finish its configured rounds.")
        if server_process.exitcode != 0:
            raise RuntimeError(
                f"Flower server exited with code {server_process.exitcode}."
            )
        try:
            succeeded, result = result_queue.get(timeout=5)
        except queue.Empty as error:
            raise RuntimeError("Flower server returned no aggregated model.") from error
        if not succeeded:
            raise RuntimeError(f"Flower server training failed: {result}")
        final_weights = np.asarray(result, dtype=np.float64)
        if final_weights.shape != (training_features.shape[1] + 1,):
            raise RuntimeError("Flower did not produce a final aggregated model.")

        return final_weights, client_sizes
    finally:
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=5)
        result_queue.close()


def run_training(
    data_path: Path | str = DEFAULT_DATA_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    rounds: int = 15,
    local_epochs: int = 4,
) -> dict[str, Any]:
    data = load_dataset(data_path)
    train_frame, test_frame = train_test_split(
        data, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )
    categories = sorted(train_frame[APPLICATION_COLUMN].unique().tolist())

    train_features = encode_features(train_frame, categories)
    test_features = encode_features(test_frame, categories)
    train_targets = train_frame[TARGET_COLUMN].to_numpy(dtype=np.float64) / 100.0
    test_targets = test_frame[TARGET_COLUMN].to_numpy(dtype=np.float64)

    initial_weights = np.zeros(train_features.shape[1] + 1, dtype=np.float64)
    centralized_weights = _train_epochs(
        train_features,
        train_targets,
        initial_weights,
        rounds * local_epochs,
        RANDOM_STATE,
    )
    federated_weights, client_sizes = _train_federated(
        train_features, train_targets, rounds, local_epochs
    )

    centralized_predictions = predict_resource_allocation(
        test_frame, centralized_weights, categories
    )
    federated_predictions = predict_resource_allocation(
        test_frame, federated_weights, categories
    )
    metrics = {
        "Centralized": _score(test_targets, centralized_predictions),
        "Federated": _score(test_targets, federated_predictions),
    }
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path / "global_model.npz",
        weights=federated_weights,
        categories=np.asarray(categories, dtype=str),
    )
    predictions = pd.DataFrame(
        {
            "Actual": test_targets,
            "Centralized": centralized_predictions,
            "Federated": federated_predictions,
        },
        index=test_frame.index,
    ).sort_index()
    predictions.to_csv(output_path / "predictions.csv", index=False)
    summary = {
        "metrics": metrics,
        "test_rows": len(test_targets),
        "training_rows": len(train_targets),
        "client_count": CLIENT_COUNT,
        "client_rows": client_sizes,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "features": list(FEATURE_COLUMNS),
        "applications": categories,
    }
    (output_path / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Training rows: {len(train_targets)} | Test rows: {len(test_targets)}")
    print(f"Flower clients: {client_sizes} | Rounds: {rounds}")
    for model_name, scores in metrics.items():
        print(
            f"{model_name}: MAE={scores['MAE']:.4f}, "
            f"RMSE={scores['RMSE']:.4f}, R2={scores['R2']:.4f}"
        )
    print(f"Saved model and evaluation artifacts to {output_path.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare centralized and Flower federated models."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--local-epochs", type=int, default=4)
    args = parser.parse_args()
    run_training(args.data, args.output, args.rounds, args.local_epochs)


if __name__ == "__main__":
    main()
