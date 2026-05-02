import asyncio
import json
import logging
import os
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..document_processing.document_processor_factory import DocumentProcessorFactory
from ..models.data_source_model import GitHubSource
from ..rag.builder import Builder
from ..scrapper.github_scrapper import GithubScrapper
from ..vectorstore.vector_store import (
    FileProcessingError,
    IngestionResult,
    VectorStore,
)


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


def _ingest_single_file_with_incremental(
    vector_store: VectorStore,
    file_path: str,
    factory: DocumentProcessorFactory,
    incremental: bool = True,
) -> Tuple[int, bool, Optional[str]]:
    """
    Ingest a single file with optional incremental indexing support.

    This function:
    1. Keeps the original file path as source
    2. Checks manifest for incremental indexing (if enabled)
    3. Updates manifest after successful processing
    4. Handles errors properly

    Returns:
        Tuple of (status_code, is_unchanged, error_message)
        - status_code: 0 = skipped, 1 = added/updated, -1 = failed
        - is_unchanged: True if file was unchanged (skipped due to incremental)
        - error_message: Error message if failed
    """
    indexer = vector_store._get_incremental_indexer()
    manifest = indexer.get_manifest() if indexer else None

    if incremental and manifest:
        file_info = manifest.get_file_info(file_path)
        if file_info:
            record = manifest.get_record(file_path)
            if record:
                has_changed = manifest._file_has_changed(file_path, file_info)
                if not has_changed:
                    logger.info(f"File unchanged, skipping: {file_path}")
                    return (0, True, None)

    try:
        chunks, classes = vector_store._process_file(
            file_path, factory, vector_store._flatten_metadata
        )

        if incremental and manifest:
            existing_record = manifest.get_record(file_path)
            if existing_record:
                try:
                    vector_store.delete_documents_by_source(file_path)
                    vector_store.delete_class_documents_by_source(file_path)
                except Exception as e:
                    logger.warning(f"Failed to remove old version of {file_path}: {e}")

        chunk_ids: List[str] = []
        class_chunk_ids: List[str] = []

        if chunks:
            chunk_ids = vector_store.add_documents(chunks)
        if classes:
            class_chunk_ids = vector_store.add_class_documents(classes)

        if incremental and manifest:
            manifest.update_record(
                file_path=file_path,
                chunk_ids=chunk_ids,
                class_chunk_ids=class_chunk_ids,
            )
            try:
                manifest.save()
            except Exception as e:
                logger.error(f"Failed to save manifest after processing {file_path}: {e}")

        logger.info(f"Successfully processed: {file_path}")
        return (1, False, None)

    except FileProcessingError as e:
        logger.error(f"Failed to process {file_path}: {e}")

        if incremental and manifest:
            manifest.update_record(
                file_path=file_path,
                chunk_ids=[],
                class_chunk_ids=[],
                error_message=str(e),
            )
            try:
                manifest.save()
            except Exception:
                pass

        return (-1, False, str(e))

    except Exception as e:
        logger.error(f"Unexpected error processing {file_path}: {e}")
        return (-1, False, str(e))


def _ingest_file_paths(
    vector_store: VectorStore,
    file_paths: List[str],
    incremental: bool = True,
) -> Dict[str, Any]:
    """
    Ingest specific file paths with proper incremental indexing support.

    IMPORTANT: This function keeps the original file paths as source,
    so the manifest will correctly track these files for future incremental updates.

    Args:
        vector_store: The vector store instance
        file_paths: List of file paths to ingest
        incremental: Whether to use incremental indexing

    Returns:
        Dictionary with statistics
    """
    factory = DocumentProcessorFactory(
        custom_processors=getattr(vector_store, "custom_processors", {})
    )

    missing = [fp for fp in file_paths if not os.path.isfile(fp)]
    if missing:
        raise ValueError(f"Files not found: {missing}")

    files_added = 0
    files_unchanged = 0
    files_failed = 0
    first_error: Optional[str] = None

    for file_path in file_paths:
        status, is_unchanged, error_msg = _ingest_single_file_with_incremental(
            vector_store=vector_store,
            file_path=file_path,
            factory=factory,
            incremental=incremental,
        )

        if is_unchanged:
            files_unchanged += 1
        elif status == 1:
            files_added += 1
        elif status == -1:
            files_failed += 1
            if first_error is None:
                first_error = error_msg

    logger.info(
        f"Ingested {len(file_paths)} files: "
        f"{files_added} added/updated, {files_unchanged} unchanged, {files_failed} failed"
    )

    return {
        "files_added": files_added,
        "files_updated": 0,
        "files_deleted": 0,
        "files_unchanged": files_unchanged,
        "used_incremental": incremental,
        "fallback_reason": first_error,
    }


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

        total_stats: Dict[str, Any] = {
            "files_added": 0,
            "files_updated": 0,
            "files_deleted": 0,
            "files_unchanged": 0,
            "used_incremental": body.incremental,
            "fallback_reason": None,
        }

        def _do_ingest() -> Dict[str, Any]:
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
                file_stats = _ingest_file_paths(
                    vector_store=vector_store,
                    file_paths=body.file_paths,
                    incremental=body.incremental,
                )
                total_stats["files_added"] += file_stats["files_added"]
                total_stats["files_updated"] += file_stats["files_updated"]
                total_stats["files_deleted"] += file_stats["files_deleted"]
                total_stats["files_unchanged"] += file_stats["files_unchanged"]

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
        """
        Ingest uploaded files.

        NOTE: Uploaded files are saved to a temporary directory for processing.
        Since they don't have a persistent original path, incremental indexing
        for future runs will not work (the temporary path won't exist).

        For proper incremental indexing, use the data_path or file_paths parameters
        with persistent file locations.
        """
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
                file_paths: List[str] = []
                for filename, content in saved:
                    dest = os.path.join(tmp_dir, filename)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as f:
                        f.write(content)
                    file_paths.append(dest)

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
                message=f"Ingested {len(saved)} file(s): {names}\n(Note: Uploaded files use temporary paths. For incremental indexing, use data_path or file_paths with persistent locations.)",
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
