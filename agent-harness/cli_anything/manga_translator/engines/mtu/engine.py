"""MTU (manga-translator-ui) vision/inpaint/render engine implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.models import (
    EngineCapabilities,
    HealthStatus,
    TextBlock,
)
from cli_anything.manga_translator.engines.mtu.worker_client import (
    WORKER_RUNTIME_PATH,
    PersistentBackendWorker,
    find_backend_python,
    find_repo_root,
    run_backend_stage,
)
from cli_anything.manga_translator.infra.config_store import list_engine_params
from cli_anything.manga_translator.infra.paths import deep_merge_dict


class MtuSession:
    """Long-lived MTU GPU worker session implementing ``EngineSession``."""

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        backend_python: Optional[str] = None,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> None:
        self.repo_root = repo_root
        self.backend_python = backend_python
        self._base_overrides = dict(config_overrides or {})
        self._timeout_sec = int(timeout_sec)
        self._worker: Optional[PersistentBackendWorker] = None

    def _ensure_worker(self) -> PersistentBackendWorker:
        if self._worker is None:
            self._worker = PersistentBackendWorker(
                repo_root=self.repo_root,
                backend_python=self.backend_python,
            )
        return self._worker

    def _merge_overrides(self, config_overrides: Optional[dict[str, Any]]) -> dict[str, Any]:
        if not config_overrides:
            return dict(self._base_overrides)
        return deep_merge_dict(self._base_overrides, config_overrides)

    def __enter__(self) -> "MtuSession":
        self._ensure_worker()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        if self._worker is not None:
            try:
                self._worker.close()
            finally:
                self._worker = None

    def extract_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self._ensure_worker().run_stage(
            "extract",
            [image_path],
            config_overrides=self._merge_overrides(config_overrides),
            overwrite=overwrite,
            timeout_sec=self._timeout_sec,
        )

    def read_page_blocks(
        self,
        image_path: str,
        *,
        ordered: bool = True,
        right_to_left: bool = True,
    ) -> list[TextBlock]:
        from cli_anything.manga_translator.engines.mtu.storage import (
            read_page_blocks as _storage_read_page_blocks,
        )

        return _storage_read_page_blocks(
            image_path,
            ordered=ordered,
            right_to_left=right_to_left,
        )

    def inpaint_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self._ensure_worker().run_stage(
            "inpaint",
            [image_path],
            config_overrides=self._merge_overrides(config_overrides),
            overwrite=overwrite,
            timeout_sec=self._timeout_sec,
        )

    def apply_translations(
        self,
        project: dict[str, Any],
        patch: dict[str, Any],
        *,
        keep_original_txt: bool = False,
        styles_presets: Optional[dict[str, dict[str, Any]]] = None,
        session: Optional[Any] = None,
        postprocess: bool = True,
    ) -> dict[str, Any]:
        from cli_anything.manga_translator.engines.mtu.storage import (
            apply_translations as _storage_apply_translations,
        )

        return _storage_apply_translations(
            project,
            patch,
            keep_original_txt=keep_original_txt,
            styles_presets=styles_presets,
            session=session,
            postprocess=postprocess,
        )

    def render_page(
        self,
        image_path: str,
        *,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self._ensure_worker().run_stage(
            "render",
            [image_path],
            config_overrides=self._merge_overrides(config_overrides),
            output_dir=output_dir,
            save_to_chinese_dir=save_to_chinese_dir,
            output_format=output_format,
            overwrite=overwrite,
            timeout_sec=self._timeout_sec,
        )


class MtuEngine:
    """MangaTranslator UI/Core vision, inpainting, and rendering engine backend."""

    name: str = "mtu"
    CAPABILITIES: EngineCapabilities = EngineCapabilities(
        name="mtu",
        supports_extract=True,
        supports_inpaint=True,
        supports_render=True,
        supports_builtin_translate=True,
        supports_persistent_session=True,
        supports_gpu=True,
        supports_concurrent_pages=True,
        uses_project_artifacts=True,
        supports_inpaint_stage=True,
        supports_external_edit=True,
        supports_openai_bridge=False,
        output_formats=("png", "jpg", "webp", "psd"),
    )

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        backend_python: Optional[str] = None,
    ) -> None:
        self.repo_root = repo_root
        self.backend_python = backend_python

    def capabilities(self) -> EngineCapabilities:
        return self.CAPABILITIES

    def health_check(self) -> HealthStatus:
        try:
            root = self.repo_root or find_repo_root()
            py_exe = self.backend_python or find_backend_python(root)
            runtime_ok = WORKER_RUNTIME_PATH.is_file()
            if not runtime_ok:
                return HealthStatus(
                    ok=False,
                    backend=self.name,
                    detail="MTU worker runtime script missing",
                    error=f"Missing {WORKER_RUNTIME_PATH}",
                    exit_code=1,
                )
            return HealthStatus(
                ok=True,
                backend=self.name,
                detail=f"MTU backend ready ({py_exe})",
                extra={
                    "repo_root": str(root),
                    "backend_python": py_exe,
                    "worker_runtime": str(WORKER_RUNTIME_PATH),
                },
            )
        except Exception as exc:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail="MTU backend unavailable",
                error=str(exc),
                exit_code=1,
            )

    def check_health(self) -> HealthStatus:
        """Alias for ``health_check()``."""
        return self.health_check()

    def run_stage(
        self,
        stage: str,
        image_paths: list[str],
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        return run_backend_stage(
            stage,
            image_paths,
            config_overrides=config_overrides,
            output_dir=output_dir,
            save_to_chinese_dir=save_to_chinese_dir,
            output_format=output_format,
            overwrite=overwrite,
            timeout_sec=timeout_sec,
            repo_root=self.repo_root,
            backend_python=self.backend_python,
        )

    def open_session(
        self,
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> MtuSession:
        return MtuSession(
            repo_root=self.repo_root,
            backend_python=self.backend_python,
            config_overrides=config_overrides,
            timeout_sec=timeout_sec,
        )

    def list_params(self, section: Optional[str] = None) -> dict[str, Any]:
        return list_engine_params(section=section, repo_root=self.repo_root)


__all__ = [
    "MtuEngine",
    "MtuSession",
]
