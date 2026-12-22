from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import uuid

import joblib


class ModelPersistenceError(Exception):
    """Raised when a model persistence operation fails."""


@dataclass
class StoredModel:
    model_id: str
    algorithm: str
    task: str
    created_at: str
    parameters: dict[str, Any]
    feature_names: list[str]
    target_column: str | None
    model_path: str
    metadata_path: str


class ModelStore:
    """
    Handles saving, loading, listing and deleting trained models.

    Each saved model has:
    - A unique model ID.
    - A serialized model and preprocessing pipeline.
    - A JSON metadata file.
    """

    def __init__(self, storage_directory: str | Path = "model_storage"):
        self.storage_directory = Path(storage_directory)
        self.storage_directory.mkdir(parents=True, exist_ok=True)

    def save_model(
        self,
        model: Any,
        algorithm: str,
        task: str,
        parameters: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
        preprocessing_pipeline: Any = None,
        target_column: str | None = None,
    ) -> StoredModel:

        if model is None:
            raise ModelPersistenceError("Model cannot be None.")

        if not algorithm or not isinstance(algorithm, str):
            raise ModelPersistenceError("A valid algorithm name is required.")

        if task not in {"regression", "clustering"}:
            raise ModelPersistenceError(
                "Task must be 'regression' or 'clustering'."
            )

        model_id = str(uuid.uuid4())

        model_path = self.storage_directory / f"{model_id}.joblib"
        metadata_path = self.storage_directory / f"{model_id}.json"

        created_at = datetime.now(timezone.utc).isoformat()

        artifact = {
            "model": model,
            "preprocessing_pipeline": preprocessing_pipeline,
        }

        metadata = {
            "model_id": model_id,
            "algorithm": algorithm,
            "task": task,
            "created_at": created_at,
            "parameters": parameters or {},
            "feature_names": feature_names or [],
            "target_column": target_column,
        }

        try:
            joblib.dump(artifact, model_path)

            with metadata_path.open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, default=str)

        except Exception as exc:
            model_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)

            raise ModelPersistenceError(
                f"Failed to save model: {exc}"
            ) from exc

        return StoredModel(
            model_id=model_id,
            algorithm=algorithm,
            task=task,
            created_at=created_at,
            parameters=metadata["parameters"],
            feature_names=metadata["feature_names"],
            target_column=target_column,
            model_path=str(model_path),
            metadata_path=str(metadata_path),
        )

    def load_model(self, model_id: str) -> dict[str, Any]:

        self._validate_model_id(model_id)

        model_path = self.storage_directory / f"{model_id}.joblib"
        metadata_path = self.storage_directory / f"{model_id}.json"

        if not model_path.exists() or not metadata_path.exists():
            raise ModelPersistenceError(
                f"Stored model '{model_id}' was not found."
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            artifact = joblib.load(model_path)

            if not isinstance(artifact, dict):
                raise ModelPersistenceError(
                    "Invalid model artifact format."
                )

            if "model" not in artifact:
                raise ModelPersistenceError(
                    "Model artifact does not contain a model."
                )

            return {
                "metadata": metadata,
                "model": artifact["model"],
                "preprocessing_pipeline": artifact.get(
                    "preprocessing_pipeline"
                ),
            }

        except ModelPersistenceError:
            raise

        except Exception as exc:
            raise ModelPersistenceError(
                f"Failed to load model: {exc}"
            ) from exc

    def list_models(self) -> list[dict[str, Any]]:

        models = []

        for metadata_path in self.storage_directory.glob("*.json"):
            try:
                with metadata_path.open("r", encoding="utf-8") as file:
                    metadata = json.load(file)

                model_id = metadata.get("model_id")
                if not model_id:
                    continue

                model_path = self.storage_directory / f"{model_id}.joblib"

                if model_path.exists():
                    models.append(metadata)

            except (OSError, json.JSONDecodeError):
                continue

        return sorted(
            models,
            key=lambda item: item.get("created_at", ""),
            reverse=True,
        )

    def delete_model(self, model_id: str) -> bool:

        self._validate_model_id(model_id)

        model_path = self.storage_directory / f"{model_id}.joblib"
        metadata_path = self.storage_directory / f"{model_id}.json"

        if not model_path.exists() and not metadata_path.exists():
            return False

        try:
            model_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)

        except OSError as exc:
            raise ModelPersistenceError(
                f"Failed to delete model: {exc}"
            ) from exc

        return True

    @staticmethod
    def _validate_model_id(model_id: str) -> None:

        if not isinstance(model_id, str):
            raise ModelPersistenceError("Model ID must be a string.")

        try:
            parsed_id = uuid.UUID(model_id)

        except (ValueError, AttributeError, TypeError) as exc:
            raise ModelPersistenceError(
                "Invalid model ID format."
            ) from exc

        if str(parsed_id) != model_id:
            raise ModelPersistenceError("Invalid model ID format.")