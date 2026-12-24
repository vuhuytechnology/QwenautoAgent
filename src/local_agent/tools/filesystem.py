"""Workspace-restricted file system tools (Phase 1 MVP)."""

from __future__ import annotations

import fnmatch
import mimetypes
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.security.validators import SensitiveFileDetector, WorkspacePathValidator
from local_agent.tools.base import BaseTool, ToolContext


class ListDirectoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", description="Relative directory path inside the workspace.")
    recursive: bool = Field(default=False, description="List entries recursively if true.")
    max_entries: int = Field(default=100, ge=1, le=500)


class DirectoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    relative_path: str
    entry_type: str
    size_bytes: int


class ListDirectoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str
    entries: list[DirectoryEntry]
    total_returned: int
    truncated: bool


class ReadFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Relative path to the file inside the workspace.")
    max_chars: int | None = Field(default=None, ge=100, le=50000)


class ReadFileOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    content: str
    size_bytes: int
    truncated: bool


class SearchFilesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(description="Glob filename pattern (e.g. '*.md') or substring query.")
    path: str = Field(default=".", description="Relative subdirectory inside the workspace.")
    content_query: str | None = Field(
        default=None, description="Optional case-insensitive text substring to search inside text files."
    )
    max_results: int = Field(default=50, ge=1, le=200)


class SearchMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relative_path: str
    match_type: str
    snippet: str = ""


class SearchFilesOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str
    matches: list[SearchMatch]
    total_matches: int
    truncated: bool


class CreateDirectoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Relative directory path to create inside the workspace.")


class CreateDirectoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    created: bool
    verified_exists: bool


class CreateFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Relative file path to create inside the workspace.")
    content: str = Field(description="UTF-8 text content to write to the file.")
    overwrite: bool = Field(
        default=False,
        description="Set true only to overwrite an existing file.",
    )


class CreateFileOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    bytes_written: int
    verified_exists: bool
    overwritten: bool


class GetFileInfoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Relative path to a file or directory inside the workspace.")


class GetFileInfoOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    exists: bool
    entry_type: str
    size_bytes: int
    modified_at: str
    extension: str


def _validator(ctx: ToolContext) -> WorkspacePathValidator:
    return WorkspacePathValidator(ctx.workspace_root)


def _sensitive(ctx: ToolContext) -> SensitiveFileDetector:
    return SensitiveFileDetector(ctx.config.security.sensitive_file_patterns)


def _list_directory(
    args: ListDirectoryInput, ctx: ToolContext
) -> tuple[ListDirectoryOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=True)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: '{args.path}'")
    if not target.is_dir():
        raise NotADirectoryError(f"Path is not a directory: '{args.path}'")

    entries: list[DirectoryEntry] = []
    truncated = False
    iterator = target.rglob("*") if args.recursive else target.iterdir()
    for item in sorted(iterator, key=lambda p: p.as_posix().lower()):
        if val._is_reparse_point_or_symlink(item):
            continue
        if sens.is_sensitive(item):
            continue
        stat_info = item.stat()
        entries.append(
            DirectoryEntry(
                name=item.name,
                relative_path=val.to_relative(item),
                entry_type="directory" if item.is_dir() else "file",
                size_bytes=stat_info.st_size if item.is_file() else 0,
            )
        )
        if len(entries) >= args.max_entries:
            truncated = True
            break

    return (
        ListDirectoryOutput(
            directory=val.to_relative(target),
            entries=entries,
            total_returned=len(entries),
            truncated=truncated,
        ),
        [],
        False,
    )


def _read_file(
    args: ReadFileInput, ctx: ToolContext
) -> tuple[ReadFileOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=False)
    if sens.is_sensitive(target):
        raise PermissionError(f"Access to sensitive file '{target.name}' is denied.")
    if not target.exists():
        raise FileNotFoundError(f"File not found: '{args.path}'")
    if not target.is_file():
        raise IsADirectoryError(f"Path is a directory, not a file: '{args.path}'")

    size_bytes = target.stat().st_size
    if size_bytes > ctx.config.agent.max_file_size_bytes:
        raise ValueError(
            f"File '{args.path}' is {size_bytes} bytes, exceeding limit {ctx.config.agent.max_file_size_bytes} bytes."
        )

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    limit = min(args.max_chars or ctx.config.agent.max_output_chars, ctx.config.agent.max_output_chars)
    truncated = len(raw_text) > limit
    artifacts: list[ArtifactRef] = []
    if truncated and ctx.artifact_store is not None:
        artifacts.append(
            ctx.artifact_store.save_text(
                task_id=ctx.task_id,
                name=f"full_{target.name}",
                text=raw_text,
                artifact_type="file_dump",
            )
        )

    return (
        ReadFileOutput(
            path=val.to_relative(target),
            content=raw_text[:limit],
            size_bytes=size_bytes,
            truncated=truncated,
        ),
        artifacts,
        True,  # File contents are treated as untrusted data to defend against prompt injection
    )


def _search_files(
    args: SearchFilesInput, ctx: ToolContext
) -> tuple[SearchFilesOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=True)
    if not target.exists() or not target.is_dir():
        raise FileNotFoundError(f"Search directory does not exist: '{args.path}'")

    matches: list[SearchMatch] = []
    truncated = False
    pat_low = args.pattern.lower()
    content_q = args.content_query.lower() if args.content_query else None
    max_file_bytes = ctx.config.agent.max_file_size_bytes

    for root_str, dirnames, filenames in os.walk(target, followlinks=False):
        root_path = Path(root_str)
        # Do not descend into symlinks/junctions
        dirnames[:] = [
            d for d in sorted(dirnames) if not val._is_reparse_point_or_symlink(root_path / d)
        ]
        for fname in sorted(filenames):
            fpath = root_path / fname
            if val._is_reparse_point_or_symlink(fpath) or sens.is_sensitive(fpath):
                continue
            rel = val.to_relative(fpath)
            name_matched = (
                fnmatch.fnmatch(fname.lower(), pat_low)
                or pat_low in fname.lower()
                or pat_low in rel.lower()
            )
            if name_matched and content_q is None:
                matches.append(SearchMatch(relative_path=rel, match_type="filename"))
            elif content_q is not None and (args.pattern == "*" or name_matched):
                try:
                    if fpath.stat().st_size > max_file_bytes:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                idx = text.lower().find(content_q)
                if idx != -1:
                    start = max(0, idx - 40)
                    end = min(len(text), idx + len(content_q) + 80)
                    snippet = text[start:end].replace("\n", " ").strip()
                    matches.append(
                        SearchMatch(relative_path=rel, match_type="content", snippet=snippet)
                    )
            if len(matches) >= args.max_results:
                truncated = True
                break
        if truncated:
            break

    return (
        SearchFilesOutput(
            directory=val.to_relative(target),
            matches=matches,
            total_matches=len(matches),
            truncated=truncated,
        ),
        [],
        bool(content_q),
    )


def _create_directory(
    args: CreateDirectoryInput, ctx: ToolContext
) -> tuple[CreateDirectoryOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=False)
    if sens.is_sensitive(target):
        raise PermissionError(f"Creating sensitive directory '{target.name}' is denied.")
    existed = target.exists()
    target.mkdir(parents=True, exist_ok=True)
    verified = target.is_dir()
    if not verified:
        raise OSError(f"Failed to verify created directory: '{args.path}'")
    return (
        CreateDirectoryOutput(
            path=val.to_relative(target),
            created=not existed,
            verified_exists=verified,
        ),
        [],
        False,
    )


def _create_file(
    args: CreateFileInput, ctx: ToolContext
) -> tuple[CreateFileOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=False)
    if sens.is_sensitive(target):
        raise PermissionError(f"Writing sensitive file '{target.name}' is denied.")
    encoded = args.content.encode("utf-8")
    if len(encoded) > ctx.config.agent.max_file_size_bytes:
        raise ValueError(
            f"Content size ({len(encoded)} bytes) exceeds max file size ({ctx.config.agent.max_file_size_bytes} bytes)."
        )

    existed = target.exists()
    if existed and not args.overwrite:
        raise FileExistsError(
            f"File '{args.path}' already exists. Set overwrite=true to replace it."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    # Re-check parent path has no symlinks after mkdir
    val._validate_segments_no_links(target)
    target.write_bytes(encoded)

    # Deterministic post-write verification
    if not target.is_file():
        raise OSError(f"Verification failed: '{args.path}' does not exist after write.")
    actual_size = target.stat().st_size
    if actual_size != len(encoded):
        raise OSError(
            f"Verification failed: expected {len(encoded)} bytes, found {actual_size} bytes."
        )

    artifacts: list[ArtifactRef] = []
    if ctx.artifact_store is not None:
        mime, _ = mimetypes.guess_type(target.name)
        artifacts.append(
            ctx.artifact_store.register_existing_file(
                task_id=ctx.task_id,
                path=target,
                artifact_type="workspace_file",
                mime_type=mime or "text/plain; charset=utf-8",
            )
        )

    return (
        CreateFileOutput(
            path=val.to_relative(target),
            bytes_written=actual_size,
            verified_exists=True,
            overwritten=existed,
        ),
        artifacts,
        False,
    )


def _get_file_info(
    args: GetFileInfoInput, ctx: ToolContext
) -> tuple[GetFileInfoOutput, list[ArtifactRef], bool]:
    val = _validator(ctx)
    sens = _sensitive(ctx)
    target = val.validate(args.path, allow_root=True)
    if sens.is_sensitive(target):
        raise PermissionError(f"Inspecting sensitive file '{target.name}' is denied.")
    if not target.exists():
        return (
            GetFileInfoOutput(
                path=val.to_relative(target),
                exists=False,
                entry_type="missing",
                size_bytes=0,
                modified_at="",
                extension=target.suffix,
            ),
            [],
            False,
        )
    st = target.stat()
    entry_type = "directory" if target.is_dir() else "file"
    mod_iso = datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()
    return (
        GetFileInfoOutput(
            path=val.to_relative(target),
            exists=True,
            entry_type=entry_type,
            size_bytes=st.st_size if target.is_file() else 0,
            modified_at=mod_iso,
            extension=target.suffix,
        ),
        [],
        False,
    )


def build_filesystem_tools(default_timeout: float = 15.0) -> list[BaseTool]:
    """Return all 6 workspace-restricted filesystem tools."""
    return [
        BaseTool(
            name="list_directory",
            description="List files and subdirectories inside the configured workspace.",
            input_schema=ListDirectoryInput,
            output_schema=ListDirectoryOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_list_directory,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="read_file",
            description="Read UTF-8 text content from a file inside the configured workspace.",
            input_schema=ReadFileInput,
            output_schema=ReadFileOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_read_file,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="search_files",
            description="Search files by filename glob/substring and optional text content inside the workspace.",
            input_schema=SearchFilesInput,
            output_schema=SearchFilesOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_search_files,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="create_directory",
            description="Create a directory inside the configured workspace and verify it exists.",
            input_schema=CreateDirectoryInput,
            output_schema=CreateDirectoryOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.WORKSPACE_WRITE],
            timeout_seconds=default_timeout,
            handler=_create_directory,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="create_file",
            description="Create a UTF-8 text file inside the workspace and verify written bytes. Overwriting requires overwrite=true and human approval.",
            input_schema=CreateFileInput,
            output_schema=CreateFileOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.WORKSPACE_WRITE],
            timeout_seconds=default_timeout,
            handler=_create_file,  # type: ignore[arg-type]
            idempotent=False,
        ),
        BaseTool(
            name="get_file_info",
            description="Get metadata (existence, type, size, modified time) for a workspace path.",
            input_schema=GetFileInfoInput,
            output_schema=GetFileInfoOutput,
            category=ToolCategory.FILESYSTEM,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_get_file_info,  # type: ignore[arg-type]
            idempotent=True,
        ),
    ]


def register_filesystem_tools(registry: Any, default_timeout: float = 15.0) -> None:
    for tool in build_filesystem_tools(default_timeout=default_timeout):
        registry.register(tool)
