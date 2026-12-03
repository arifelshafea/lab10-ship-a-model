"""Save and load versioned models with integrity verification."""

import hashlib
import json
import re
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib

# Define the supported version naming pattern.
VERSION_PATTERN = re.compile(r"v(\d{4,})")


# Calculate the SHA-256 hash of a saved model file.
def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


# Record the Python and library versions used by the project.
def library_versions() -> dict[str, str]:
    libraries = (
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "PyYAML",
        "gradio",
    )

    versions = {name: version(name) for name in libraries}

    versions["python"] = sys.version.split()[0]

    return versions


# Manage versioned model storage.
class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # Return all available model versions in numerical order.
    def available_versions(self) -> list[str]:
        if not self.root.exists():
            return []

        versions = [
            path.name
            for path in self.root.iterdir()
            if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
        ]

        return sorted(
            versions,
            key=lambda name: int(name[1:]),
        )

    # Determine the next available version without overwriting.
    def next_version(self) -> str:
        versions = self.available_versions()

        if not versions:
            return "v0001"

        number = int(versions[-1][1:]) + 1

        return f"v{number:04d}"

    # Save a trained model and its associated metadata.
    def save(
        self,
        model: Any,
        metadata: dict[str, Any],
    ) -> str:
        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Reserve a new directory without replacing existing versions.
        while True:
            model_version = self.next_version()
            version_dir = self.root / model_version

            try:
                version_dir.mkdir(exist_ok=False)
                break

            except FileExistsError:
                continue

        model_path = version_dir / "model.joblib"
        metadata_path = version_dir / "metadata.json"

        try:
            # Save the fitted model.
            joblib.dump(model, model_path)

            # Add version and integrity information.
            saved_metadata = {
                **metadata,
                "version": model_version,
                "model_file": "model.joblib",
                "model_sha256": file_hash(model_path),
                "library_versions": library_versions(),
            }

            # Save metadata as readable JSON.
            with metadata_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    saved_metadata,
                    file,
                    indent=2,
                    allow_nan=False,
                )

                file.write("\n")

        except Exception:
            # Remove only the incomplete version created by this save.
            shutil.rmtree(version_dir)
            raise

        return model_version

    # Resolve an explicit version name or the latest version.
    def resolve_version(self, model_version: str) -> str:
        available = self.available_versions()

        available_text = ", ".join(available) if available else "none"

        if model_version == "latest" and available:
            return available[-1]

        if model_version not in available:
            raise ValueError(
                f"Model version '{model_version}' not found. "
                f"Available versions: {available_text}."
            )

        return model_version

    # Read the metadata associated with a saved version.
    def load_metadata(
        self,
        model_version: str,
    ) -> dict[str, Any]:
        resolved = self.resolve_version(model_version)

        metadata_path = self.root / resolved / "metadata.json"

        try:
            with metadata_path.open(
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read metadata for {resolved}: {error}"
            ) from error

        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid metadata for {resolved}.")

        if metadata.get("version") != resolved:
            raise ValueError(f"Metadata version mismatch for {resolved}.")

        return metadata

    # Verify model integrity before deserialization.
    def load(
        self,
        model_version: str = "latest",
    ) -> tuple[Any, dict[str, Any]]:
        resolved = self.resolve_version(model_version)

        metadata = self.load_metadata(resolved)

        model_path = self.root / resolved / "model.joblib"

        if not model_path.is_file():
            raise ValueError(f"Model file missing for version {resolved}.")

        expected_hash = metadata.get("model_sha256")

        if not isinstance(expected_hash, str):
            raise ValueError(f"Model hash missing for version {resolved}.")

        actual_hash = file_hash(model_path)

        # Refuse damaged or modified model files before loading.
        if actual_hash != expected_hash:
            raise ValueError(
                f"Model hash mismatch for {resolved}. "
                "The model file may be damaged or modified."
            )

        # Only load trusted model files created by this project.
        model = joblib.load(model_path)

        return model, metadata
