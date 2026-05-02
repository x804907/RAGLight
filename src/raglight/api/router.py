import asyncio
import json
import logging
import os
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..document_processing.document_processor_factory import DocumentProcessorFactory
from ..models.data_source_model import GitHubSource
from ..rag.builder import Builder
from ..scrapper.github_scrapper import GithubScrapper
from ..vectorstore.vector_store import IngestionResult


logger = logging.getLogger(__name__)


class GenerateRequest(BaseModel):
    question: str


class GenerateResponse(BaseModel):
    answer: str


class IngestRequest(BaseModel):
    data_path: Optional[str] = None
    file_paths: Optional[List[str]] = None
    github_url: Optional[str] = None
    github_branch: str = "main"
    incremental: bool = True
    ignore_folders: Optional[List[str]] = None


class IngestionStats(BaseModel):
    files_added: int = 0
    files_updated: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    used_incremental: bool = True
    fallback_reason: Optional[str] = None


class IngestResponse(BaseModel):
    message: str
    stats: Optional[IngestionStats] = None


class CollectionsResponse(BaseModel):
    collections: list


class LLMConfigRequest(BaseModel):
    llm_provider: str
    llm_model: str
    llm_api_base: Optional[str] = None


class LLMConfigResponse(BaseModel):
    llm_provider: str
    llm_model: str
    llm_api_base: Optional[str] = None


def _ingestion_result_to_stats(result: IngestionResult) -> IngestionStats:
    return IngestionStats(
        files_added=result.files_added,
        files_updated=result.files_updated,
        files_deleted=result.files_deleted,
        files_unchanged=result.files_unchanged,
        used_incremental=result.used_incremental,
        fallback_reason=result.fallback_reason,
    )


def _create_temp_dir_for_files(file_paths: List[str]) -> str:
    """Create a temporary directory and symlink/copy files into it."""
    tmp_dir = tempfile.mkdtemp(prefix="raglight_ingest_")
    try:
        for fp in file_paths:
            if not os.path.isfile(fp):
                continue
            basename = os.path.basename(fp)
            dest = os.path.join(tmp_dir, basename)
            counter = 1
            while os.path.exists(dest):
                name, ext = os.path.splitext(basename)
                dest = os.path.join(tmp_dir, f"{name}_{counter}{ext}")
                counter += 1
            shutil.copy2(fp, dest)
        return tmp_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    async def health():
        return {"status": "ok"}

    @router.post("/generate", response_model=GenerateResponse)
    async def generate(request: Request, body: GenerateRequest):
        pipeline = request.app.state.pipeline
        try:
            answer = await run_in_threadpool(pipeline.generate, body.question)
            return GenerateResponse(answer=answer)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/generate/stream")
    async def generate_stream(request: Request, body: GenerateRequest):
        pipeline = request.app.state.pipeline
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def produce():
            try:
                for chunk in pipeline.generate_streaming(body.question):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, {"error": str(e)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=produce, daemon=True).start()

        async def event_stream():
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, dict) and "error" in item:
                    yield f"data: {json.dumps({'error': item['error']})}\n\n"
                    break
                yield f"data: {json.dumps({'chunk': item})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @router.post("/ingest", response_model=IngestResponse)
    async def ingest(request: Request, body: IngestRequest):
        if not body.data_path and not body.file_paths and not body.github_url:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one of: data_path, file_paths, github_url",
            )

        pipeline = request.app.state.pipeline
        vector_store = pipeline.get_vector_store()

        from ..config.settings import Settings
        ignore_folders = body.ignore_folders or Settings.DEFAULT_IGNORE_FOLDERS

        def _do_ingest() -> Dict[str, Any]:
            total_stats: Dict[str, Any] = {
                "files_added": 0,
                "files_updated": 0,
                "files_deleted": 0,
                "files_unchanged": 0,
                "used_incremental": body.incremental,
                "fallback_reason": None,
            }

            if body.data_path:
                logger.info(f"Ingesting from data_path: {body.data_path}")
                result = vector_store.ingest(
                    data_path=body.data_path,
                    ignore_folders=ignore_folders,
                    incremental=body.incremental,
                )
                total_stats["files_added"] += result.files_added
                total_stats["files_updated"] += result.files_updated
                total_stats["files_deleted"] += result.files_deleted
                total_stats["files_unchanged"] += result.files_unchanged
                if not result.used_incremental:
                    total_stats["used_incremental"] = False
                    total_stats["fallback_reason"] = result.fallback_reason

            if body.file_paths:
                logger.info(f"Ingesting {len(body.file_paths)} specific files")
                tmp_dir = _create_temp_dir_for_files(body.file_paths)
                try:
                    result = vector_store.ingest(
                        data_path=tmp_dir,
                        ignore_folders=ignore_folders,
                        incremental=body.incremental,
                    )
                    total_stats["files_added"] += result.files_added
                    total_stats["files_updated"] += result.files_updated
                    total_stats["files_deleted"] += result.files_deleted
                    total_stats["files_unchanged"] += result.files_unchanged
                    if not result.used_incremental:
                        total_stats["used_incremental"] = False
                        total_stats["fallback_reason"] = result.fallback_reason
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

            if body.github_url:
                logger.info(f"Ingesting from GitHub: {body.github_url}")
                source = GitHubSource(url=body.github_url, branch=body.github_branch)
                scrapper = GithubScrapper()
                scrapper.set_repositories([source])
                repos_path = scrapper.clone_all()
                try:
                    result = vector_store.ingest(
                        data_path=repos_path,
                        ignore_folders=ignore_folders,
                        incremental=body.incremental,
                    )
                    total_stats["files_added"] += result.files_added
                    total_stats["files_updated"] += result.files_updated
                    total_stats["files_deleted"] += result.files_deleted
                    total_stats["files_unchanged"] += result.files_unchanged
                    if not result.used_incremental:
                        total_stats["used_incremental"] = False
                        total_stats["fallback_reason"] = result.fallback_reason
                finally:
                    shutil.rmtree(repos_path, ignore_errors=True)

            return total_stats

        try:
            stats = await run_in_threadpool(_do_ingest)
            return IngestResponse(
                message="Ingestion completed successfully",
                stats=IngestionStats(**stats),
            )
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/ingest/upload",
        response_model=IngestResponse,
        openapi_extra={
            "requestBody": {
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["files"],
                            "properties": {
                                "files": {
                                    "type": "array",
                                    "items": {"type": "string", "format": "binary"},
                                },
                                "incremental": {
                                    "type": "boolean",
                                    "default": True,
                                    "description": "Whether to use incremental indexing",
                                },
                            },
                        }
                    }
                }
            }
        },
    )
    async def ingest_upload(
        request: Request,
        files: List[UploadFile] = File(...),
        incremental: bool = True,
    ):
        if not files:
            raise HTTPException(status_code=400, detail="No files provided")

        pipeline = request.app.state.pipeline
        vector_store = pipeline.get_vector_store()

        saved: List[tuple[str, bytes]] = []
        for upload in files:
            content = await upload.read()
            saved.append((upload.filename or "upload", content))

        def _do_upload() -> Dict[str, Any]:
            tmp_dir = tempfile.mkdtemp(prefix="raglight_upload_")
            try:
                for filename, content in saved:
                    dest = os.path.join(tmp_dir, filename)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as f:
                        f.write(content)

                from ..config.settings import Settings
                result = vector_store.ingest(
                    data_path=tmp_dir,
                    ignore_folders=Settings.DEFAULT_IGNORE_FOLDERS,
                    incremental=incremental,
                )
                return {
                    "files_added": result.files_added,
                    "files_updated": result.files_updated,
                    "files_deleted": result.files_deleted,
                    "files_unchanged": result.files_unchanged,
                    "used_incremental": result.used_incremental,
                    "fallback_reason": result.fallback_reason,
                }
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        try:
            stats = await run_in_threadpool(_do_upload)
            names = ", ".join(name for name, _ in saved)
            return IngestResponse(
                message=f"Ingested {len(saved)} file(s): {names}",
                stats=IngestionStats(**stats),
            )
        except Exception as e:
            logger.error(f"Upload ingestion failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/collections", response_model=CollectionsResponse)
    async def collections(request: Request):
        pipeline = request.app.state.pipeline
        vector_store = pipeline.get_vector_store()
        cols = await run_in_threadpool(vector_store.get_available_collections)
        return CollectionsResponse(collections=cols)

    @router.get("/index/status")
    async def get_index_status(request: Request):
        """Get the current indexing status, including tracked files."""
        pipeline = request.app.state.pipeline
        vector_store = pipeline.get_vector_store()

        def _get_status() -> Dict[str, Any]:
            indexed_files = vector_store.get_indexed_files()
            file_statuses = []
            for fp in indexed_files[:100]:
                status = vector_store.get_file_status(fp)
                if status:
                    file_statuses.append(status)

            return {
                "supports_incremental": vector_store.supports_incremental(),
                "total_indexed_files": len(indexed_files),
                "sample_files": file_statuses[:20],
            }

        try:
            status = await run_in_threadpool(_get_status)
            return status
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/config", response_model=LLMConfigResponse)
    async def get_config(request: Request):
        cfg = request.app.state.server_config
        return LLMConfigResponse(
            llm_provider=cfg.llm_provider,
            llm_model=cfg.llm_model,
            llm_api_base=cfg.llm_api_base,
        )

    @router.post("/config", response_model=LLMConfigResponse)
    async def update_config(request: Request, body: LLMConfigRequest):
        try:
            new_llm = await run_in_threadpool(
                lambda: Builder()
                .with_llm(
                    body.llm_provider,
                    model_name=body.llm_model,
                    api_base=body.llm_api_base,
                )
                .build_llm()
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        request.app.state.pipeline.rag.llm = new_llm
        cfg = request.app.state.server_config
        cfg.llm_provider = body.llm_provider
        cfg.llm_model = body.llm_model
        cfg.llm_api_base = body.llm_api_base
        return LLMConfigResponse(
            llm_provider=cfg.llm_provider,
            llm_model=cfg.llm_model,
            llm_api_base=cfg.llm_api_base,
        )

    return router
