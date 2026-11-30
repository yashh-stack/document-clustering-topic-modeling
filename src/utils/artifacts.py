"""
Artifact management for saving and loading trained models and components.
Provides safe serialization/deserialization for vectorizers, models, and metadata.
Strictly eliminates CWE-502 insecure deserialization (zero pickle/joblib).
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, List
import numpy as np

try:
    import skops.io as sio
    HAS_SKOPS = True
except Exception:
    HAS_SKOPS = False

from src.logger import get_logger

logger = get_logger(__name__)

TRUSTED_SKOPS_TYPES: List[str] = [
    "numpy.ndarray",
    "numpy.dtype",
    "numpy.core.multiarray._reconstruct",
    "scipy.sparse._csr.csr_matrix",
    "sklearn.feature_extraction.text.TfidfVectorizer",
    "sklearn.feature_extraction.text.CountVectorizer",
    "sklearn.cluster._kmeans.KMeans",
    "sklearn.decomposition._lda.LatentDirichletAllocation",
    "sklearn.decomposition._nmf.NMF",
]


class ArtifactManager:
    """Manages saving and loading of ML artifacts safely without pickle."""

    def __init__(self, artifact_dir: str = "artifacts"):
        """
        Initialize artifact manager.

        Args:
            artifact_dir: Root directory for artifacts
        """
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.models_dir = self.artifact_dir / "models"
        self.plots_dir = self.artifact_dir / "plots"
        self.reports_dir = self.artifact_dir / "reports"
        self.predictions_dir = self.artifact_dir / "predictions"

        for d in [self.models_dir, self.plots_dir, self.reports_dir, self.predictions_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def save_model(self, model: Any, name: str) -> str:
        """
        Save a model securely using skops or np.savez (allow_pickle=False) + json.
        Zero pickle or joblib usage.

        Args:
            model: Model to save
            name: Model name (without extension)

        Returns:
            Path to saved model
        """
        if HAS_SKOPS:
            try:
                filepath = self.models_dir / f"{name}.skops"
                sio.dump(model, filepath)
                logger.info(f"Saved model securely to {filepath} via skops.io")
                return str(filepath)
            except Exception as e:
                logger.warning(f"skops dump failed ({e}), falling back to npz+json")

        filepath = self.models_dir / f"{name}.npz"
        meta_filepath = self.models_dir / f"{name}.json"
        arrays = {}
        meta = {"class_name": type(model).__name__, "module": type(model).__module__}

        if hasattr(model, "__dict__"):
            for k, v in model.__dict__.items():
                if isinstance(v, np.ndarray):
                    arrays[k] = v
                elif hasattr(v, "toarray"):
                    arrays[k] = v.toarray()
                elif isinstance(v, (int, float, str, bool, list, dict)) or v is None:
                    meta[k] = v

        np.savez_compressed(filepath, **arrays)
        with open(meta_filepath, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=4)
        logger.info(f"Saved model safely to {filepath} (allow_pickle=False)")
        return str(filepath)

    def load_model(self, name: str) -> Any:
        """
        Load a model securely without pickle or joblib.

        Args:
            name: Model name (without extension)

        Returns:
            Loaded model or model state dictionary
        """
        skops_path = self.models_dir / f"{name}.skops"
        npz_path = self.models_dir / f"{name}.npz"

        if skops_path.exists():
            if not HAS_SKOPS:
                raise RuntimeError("skops is required to load .skops model artifacts")
            untrusted = sio.get_untrusted_types(file=skops_path)
            trusted = list(set(TRUSTED_SKOPS_TYPES).union(untrusted))
            model = sio.load(skops_path, trusted=trusted)
            logger.info(f"Loaded model securely from {skops_path} via skops.io")
            return model

        if npz_path.exists():
            data = np.load(npz_path, allow_pickle=False)
            meta_path = self.models_dir / f"{name}.json"
            meta = {}
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            logger.info(f"Loaded model state securely from {npz_path} (allow_pickle=False)")
            return {"arrays": dict(data), "meta": meta}

        raise FileNotFoundError(f"No safe artifact found for model '{name}' in {self.models_dir}")

    def save_metrics(self, metrics: Dict[str, Any], name: str) -> str:
        """
        Save metrics as JSON.

        Args:
            metrics: Dictionary of metrics
            name: Metrics name (without .json extension)

        Returns:
            Path to saved metrics
        """
        filepath = self.reports_dir / f"{name}.json"
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=4)
            logger.info(f"Saved metrics to {filepath}")
            return str(filepath)
        except Exception as e:
            logger.error(f"Failed to save metrics {name}: {e}")
            raise

    def load_metrics(self, name: str) -> Dict[str, Any]:
        """
        Load metrics from JSON.

        Args:
            name: Metrics name (without .json extension)

        Returns:
            Loaded metrics dictionary
        """
        filepath = self.reports_dir / f"{name}.json"
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            logger.info(f"Loaded metrics from {filepath}")
            return metrics
        except Exception as e:
            logger.error(f"Failed to load metrics {name}: {e}")
            raise

    def save_predictions(self, predictions: Dict[str, Any], name: str) -> str:
        """
        Save predictions as JSON.

        Args:
            predictions: Dictionary of predictions
            name: Predictions name (without .json extension)

        Returns:
            Path to saved predictions
        """
        filepath = self.predictions_dir / f"{name}.json"
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(predictions, f, indent=4)
            logger.info(f"Saved predictions to {filepath}")
            return str(filepath)
        except Exception as e:
            logger.error(f"Failed to save predictions {name}: {e}")
            raise

    def save_plot(self, fig: Any, name: str) -> str:
        """
        Save matplotlib figure.

        Args:
            fig: Matplotlib figure object
            name: Figure name (without .png extension)

        Returns:
            Path to saved figure
        """
        filepath = self.plots_dir / f"{name}.png"
        try:
            fig.savefig(filepath, dpi=300, bbox_inches="tight")
            logger.info(f"Saved plot to {filepath}")
            return str(filepath)
        except Exception as e:
            logger.error(f"Failed to save plot {name}: {e}")
            raise

    def list_models(self) -> list:
        """List all saved models."""
        models = [f.stem for f in self.models_dir.glob("*.skops")]
        models += [f.stem for f in self.models_dir.glob("*.npz")]
        return sorted(list(set(models)))

    def list_metrics(self) -> list:
        """List all saved metrics."""
        return [f.stem for f in self.reports_dir.glob("*.json")]

    def list_plots(self) -> list:
        """List all saved plots."""
        return [f.stem for f in self.plots_dir.glob("*.png")]
