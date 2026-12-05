"""Model catalog, local Hugging Face cache management, and WhisperModel lifecycle."""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Union

import huggingface_hub
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.utils import _MODELS, download_model
from huggingface_hub import constants as hf_constants
from huggingface_hub.errors import CacheNotFound

# Friendly metadata for official faster-whisper aliases.
MODEL_CATALOG_META: Dict[str, Dict[str, Any]] = {
    "tiny.en": {"params": "39M", "vram_hint": "~1 GB", "multilingual": False, "tier": "Leve"},
    "tiny": {"params": "39M", "vram_hint": "~1 GB", "multilingual": True, "tier": "Leve"},
    "base.en": {"params": "74M", "vram_hint": "~1 GB", "multilingual": False, "tier": "Leve"},
    "base": {"params": "74M", "vram_hint": "~1 GB", "multilingual": True, "tier": "Leve"},
    "small.en": {"params": "244M", "vram_hint": "~2 GB", "multilingual": False, "tier": "Equilibrado"},
    "small": {"params": "244M", "vram_hint": "~2 GB", "multilingual": True, "tier": "Equilibrado"},
    "medium.en": {"params": "769M", "vram_hint": "~3 GB", "multilingual": False, "tier": "Alta precisão"},
    "medium": {"params": "769M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Alta precisão"},
    "large-v1": {"params": "1.55B", "vram_hint": "~4-5 GB", "multilingual": True, "tier": "Máxima precisão"},
    "large-v2": {"params": "1.55B", "vram_hint": "~4-5 GB", "multilingual": True, "tier": "Máxima precisão"},
    "large-v3": {"params": "1.55B", "vram_hint": "~4-5 GB", "multilingual": True, "tier": "Máxima precisão"},
    "large": {"params": "1.55B", "vram_hint": "~4-5 GB", "multilingual": True, "tier": "Alias → large-v3"},
    "large-v3-turbo": {"params": "809M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Rápido & Preciso"},
    "turbo": {"params": "809M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Alias → large-v3-turbo"},
    "distil-small.en": {"params": "166M", "vram_hint": "~1.5 GB", "multilingual": False, "tier": "Destilado"},
    "distil-medium.en": {"params": "394M", "vram_hint": "~2 GB", "multilingual": False, "tier": "Destilado"},
    "distil-large-v2": {"params": "756M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Destilado"},
    "distil-large-v3": {"params": "756M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Destilado"},
    "distil-large-v3.5": {"params": "756M", "vram_hint": "~3 GB", "multilingual": True, "tier": "Destilado"},
}


@dataclass
class ModelLoadConfig:
    """Initialization parameters matching WhisperModel.__init__."""

    model_size_or_path: str = "large-v3-turbo"
    device: str = "auto"
    device_index: Union[int, List[int]] = 0
    compute_type: str = "default"
    cpu_threads: int = 0
    num_workers: int = 1
    download_root: Optional[str] = None
    local_files_only: bool = False
    revision: Optional[str] = None
    use_auth_token: Optional[Union[str, bool]] = None


def _resolve_cache_dir(download_root: Optional[str] = None) -> str:
    if download_root and download_root.strip():
        return os.path.expanduser(download_root.strip())
    return hf_constants.HF_HUB_CACHE


def _parse_device_index(value: Any) -> Union[int, List[int]]:
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        if len(parts) > 1:
            return [int(p) for p in parts]
        if len(parts) == 1:
            return int(parts[0])
    return 0


def _parse_auth_token(value: Any) -> Optional[Union[str, bool]]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    return s


class ModelManager:
    """Thread-safe manager for cached and loaded faster-whisper models."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Optional[WhisperModel] = None
        self._batched: Optional[BatchedInferencePipeline] = None
        self._loaded_config: Optional[ModelLoadConfig] = None
        self._loaded_at: Optional[float] = None
        self._downloads: Dict[str, Dict[str, Any]] = {}

    def scan_cached_repos(self, download_root: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Scan Hugging Face Hub cache and map repo_id -> cache metadata."""
        cache_dir = _resolve_cache_dir(download_root)
        if not os.path.isdir(cache_dir):
            return {}
        try:
            info = huggingface_hub.scan_cache_dir(cache_dir=cache_dir)
        except CacheNotFound:
            return {}

        repos: Dict[str, Dict[str, Any]] = {}
        for repo in info.repos:
            revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
            snapshot_path = str(revs[0].snapshot_path) if revs else str(repo.repo_path)
            repos[repo.repo_id] = {
                "repo_id": repo.repo_id,
                "size_on_disk": repo.size_on_disk,
                "size_on_disk_str": repo.size_on_disk_str,
                "nb_files": repo.nb_files,
                "revisions": [r.commit_hash for r in revs],
                "snapshot_path": snapshot_path,
                "last_modified": max((r.last_modified for r in revs), default=0.0),
            }
        return repos

    def list_models(self, download_root: Optional[str] = None) -> Dict[str, Any]:
        """Return official models, any extra cached repos, download tasks, and active model."""
        cache_dir = _resolve_cache_dir(download_root)
        cached = self.scan_cached_repos(download_root)

        official_list: List[Dict[str, Any]] = []
        seen_repos = set()

        for name, repo_id in _MODELS.items():
            seen_repos.add(repo_id)
            meta = MODEL_CATALOG_META.get(name, {})
            cache_entry = cached.get(repo_id)
            dl_state = self._downloads.get(name) or self._downloads.get(repo_id)
            is_loaded = (
                self._loaded_config is not None
                and self._loaded_config.model_size_or_path in (name, repo_id)
            )
            official_list.append(
                {
                    "name": name,
                    "repo_id": repo_id,
                    "params": meta.get("params", "—"),
                    "vram_hint": meta.get("vram_hint", "—"),
                    "multilingual": meta.get("multilingual", True),
                    "tier": meta.get("tier", "Oficial"),
                    "downloaded": cache_entry is not None,
                    "size_on_disk": cache_entry["size_on_disk"] if cache_entry else 0,
                    "size_on_disk_str": cache_entry["size_on_disk_str"] if cache_entry else "—",
                    "snapshot_path": cache_entry["snapshot_path"] if cache_entry else None,
                    "loaded": is_loaded,
                    "download_status": dl_state,
                }
            )

        custom_cached: List[Dict[str, Any]] = []
        for repo_id, cache_entry in cached.items():
            if repo_id in seen_repos:
                continue
            # Filter to likely whisper / ctranslate2 models or show all cached HF repos cleanly.
            is_loaded = (
                self._loaded_config is not None
                and self._loaded_config.model_size_or_path == repo_id
            )
            custom_cached.append(
                {
                    "name": repo_id,
                    "repo_id": repo_id,
                    "params": "Custom",
                    "vram_hint": "—",
                    "multilingual": True,
                    "tier": "Custom / HF Cache",
                    "downloaded": True,
                    "size_on_disk": cache_entry["size_on_disk"],
                    "size_on_disk_str": cache_entry["size_on_disk_str"],
                    "snapshot_path": cache_entry["snapshot_path"],
                    "loaded": is_loaded,
                    "download_status": self._downloads.get(repo_id),
                }
            )

        return {
            "cache_dir": cache_dir,
            "official": official_list,
            "custom": custom_cached,
            "loaded": self.get_loaded_status(),
            "downloads": dict(self._downloads),
        }

    def get_loaded_status(self) -> Optional[Dict[str, Any]]:
        """Describe the currently loaded WhisperModel instance, if any."""
        with self._lock:
            if self._model is None or self._loaded_config is None:
                return None
            return {
                "config": asdict(self._loaded_config),
                "is_multilingual": bool(self._model.model.is_multilingual),
                "supported_languages_count": len(self._model.supported_languages),
                "loaded_at": self._loaded_at,
            }

    def start_download(
        self,
        size_or_id: str,
        download_root: Optional[str] = None,
        revision: Optional[str] = None,
        use_auth_token: Optional[Union[str, bool]] = None,
    ) -> Dict[str, Any]:
        """Trigger an asynchronous model download from Hugging Face Hub."""
        key = size_or_id.strip()
        if not key:
            raise ValueError("Informe um modelo ou ID do Hugging Face.")

        existing = self._downloads.get(key)
        if existing and existing.get("status") == "downloading":
            return existing

        state = {
            "model": key,
            "status": "downloading",
            "started_at": time.time(),
            "finished_at": None,
            "path": None,
            "error": None,
        }
        self._downloads[key] = state

        def _worker() -> None:
            try:
                path = download_model(
                    key,
                    cache_dir=_resolve_cache_dir(download_root) if download_root else None,
                    revision=revision or None,
                    use_auth_token=_parse_auth_token(use_auth_token),
                )
                state["status"] = "ready"
                state["path"] = path
                state["finished_at"] = time.time()
            except Exception as exc:  # noqa: BLE001
                state["status"] = "error"
                state["error"] = str(exc)
                state["finished_at"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return state

    def delete_model(self, size_or_id: str, download_root: Optional[str] = None) -> Dict[str, Any]:
        """Remove a cached model's revisions from the Hugging Face Hub cache."""
        key = size_or_id.strip()
        repo_id = _MODELS.get(key, key)
        cache_dir = _resolve_cache_dir(download_root)

        if self._loaded_config and self._loaded_config.model_size_or_path in (key, repo_id):
            self.unload_model()

        if not os.path.isdir(cache_dir):
            raise FileNotFoundError(f"Diretório de cache não encontrado: {cache_dir}")

        info = huggingface_hub.scan_cache_dir(cache_dir=cache_dir)
        target = next((r for r in info.repos if r.repo_id == repo_id), None)
        if target is None:
            raise FileNotFoundError(f"Modelo '{repo_id}' não encontrado no cache local.")

        revisions = [rev.commit_hash for rev in target.revisions]
        freed_str = target.size_on_disk_str
        strategy = info.delete_revisions(*revisions)
        strategy.execute()
        self._downloads.pop(key, None)
        self._downloads.pop(repo_id, None)
        return {"deleted": repo_id, "freed": freed_str}

    def load_model(self, raw_config: Dict[str, Any]) -> Dict[str, Any]:
        """Load (or reuse if identical) a WhisperModel with the given initialization flags."""
        cfg = ModelLoadConfig(
            model_size_or_path=str(raw_config.get("model_size_or_path") or "large-v3-turbo").strip(),
            device=str(raw_config.get("device") or "auto").strip(),
            device_index=_parse_device_index(raw_config.get("device_index", 0)),
            compute_type=str(raw_config.get("compute_type") or "default").strip(),
            cpu_threads=int(raw_config.get("cpu_threads") or 0),
            num_workers=max(1, int(raw_config.get("num_workers") or 1)),
            download_root=(str(raw_config["download_root"]).strip() or None)
            if raw_config.get("download_root") is not None
            else None,
            local_files_only=bool(raw_config.get("local_files_only", False)),
            revision=(str(raw_config["revision"]).strip() or None)
            if raw_config.get("revision") is not None
            else None,
            use_auth_token=_parse_auth_token(raw_config.get("use_auth_token")),
        )

        with self._lock:
            if self._model is not None and self._loaded_config == cfg:
                return self.get_loaded_status() or {}

            # Unload previous model before allocating new VRAM/RAM.
            self.unload_model()

            model_kwargs: Dict[str, Any] = {
                "device": cfg.device,
                "device_index": cfg.device_index,
                "compute_type": cfg.compute_type,
                "cpu_threads": cfg.cpu_threads,
                "num_workers": cfg.num_workers,
                "local_files_only": cfg.local_files_only,
            }
            if cfg.download_root:
                model_kwargs["download_root"] = os.path.expanduser(cfg.download_root)
            if cfg.revision:
                model_kwargs["revision"] = cfg.revision
            if cfg.use_auth_token is not None:
                model_kwargs["use_auth_token"] = cfg.use_auth_token

            self._model = WhisperModel(cfg.model_size_or_path, **model_kwargs)
            self._batched = BatchedInferencePipeline(model=self._model)
            self._loaded_config = cfg
            self._loaded_at = time.time()
            return self.get_loaded_status() or {}

    def unload_model(self) -> None:
        """Release the loaded WhisperModel and reclaim memory."""
        with self._lock:
            self._batched = None
            self._model = None
            self._loaded_config = None
            self._loaded_at = None
            gc.collect()

    def ensure_loaded(self, raw_config: Dict[str, Any]) -> tuple[WhisperModel, BatchedInferencePipeline]:
        """Ensure the requested model config is loaded and return (WhisperModel, BatchedPipeline)."""
        with self._lock:
            self.load_model(raw_config)
            assert self._model is not None and self._batched is not None
            return self._model, self._batched
