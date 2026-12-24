"""Official Windows application lookup and verified installer download tools (via winget)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.security.validators import WorkspacePathValidator
from local_agent.tools.base import BaseTool, ToolContext

PROHIBITED_DOWNLOAD_NAMES = frozenset(
    {
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "cmd",
        "cmd.exe",
        "regedit",
        "regedit.exe",
        "bash",
        "bash.exe",
        "wsl",
        "wsl.exe",
        "rundll32",
        "rundll32.exe",
        "mshta",
        "mshta.exe",
        "wscript",
        "wscript.exe",
        "cscript",
        "cscript.exe",
        "taskkill",
        "taskkill.exe",
        "diskpart",
        "diskpart.exe",
        "format",
        "net",
        "sc",
        "schtasks",
    }
)

_WINGET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{1,90}$")
_SAFE_APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+()-]{0,60}$")

_ALIAS_NORMALIZATION: dict[str, str] = {
    "npp": "notepad++",
    "notepadplusplus": "notepad++",
    "notepad plus plus": "notepad++",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "7-zip": "7zip",
    "7z": "7zip",
    "obs studio": "obs",
    "google chrome": "chrome",
    "mozilla firefox": "firefox",
    "telegram desktop": "telegram",
    "vlc media player": "vlc",
}


class OfficialAppEntry(BaseModel):
    """Curated official package metadata used to verify Windows app downloads."""

    model_config = ConfigDict(extra="forbid")

    alias: str
    display_name: str
    winget_id: str
    publisher: str
    official_url: str
    check_paths: list[str] = Field(default_factory=list)
    process_names: list[str] = Field(default_factory=list)


DEFAULT_OFFICIAL_APP_CATALOG: dict[str, OfficialAppEntry] = {
    "spotify": OfficialAppEntry(
        alias="spotify",
        display_name="Spotify",
        winget_id="Spotify.Spotify",
        publisher="Spotify AB",
        official_url="https://www.spotify.com/download/windows/",
        check_paths=[
            r"%APPDATA%\Spotify\Spotify.exe",
            r"%LOCALAPPDATA%\Microsoft\WindowsApps\Spotify.exe",
        ],
        process_names=["Spotify.exe"],
    ),
    "vlc": OfficialAppEntry(
        alias="vlc",
        display_name="VLC media player",
        winget_id="VideoLAN.VLC",
        publisher="VideoLAN",
        official_url="https://www.videolan.org/vlc/",
        check_paths=[
            r"%ProgramFiles%\VideoLAN\VLC\vlc.exe",
            r"%ProgramFiles(x86)%\VideoLAN\VLC\vlc.exe",
        ],
        process_names=["vlc.exe"],
    ),
    "discord": OfficialAppEntry(
        alias="discord",
        display_name="Discord",
        winget_id="Discord.Discord",
        publisher="Discord Inc.",
        official_url="https://discord.com/download",
        check_paths=[r"%LOCALAPPDATA%\Discord\Discord.exe"],
        process_names=["Discord.exe"],
    ),
    "steam": OfficialAppEntry(
        alias="steam",
        display_name="Steam",
        winget_id="Valve.Steam",
        publisher="Valve Corporation",
        official_url="https://store.steampowered.com/about/",
        check_paths=[
            r"D:\GAME\steam.exe",
            r"%ProgramFiles(x86)%\Steam\steam.exe",
        ],
        process_names=["steam.exe"],
    ),
    "telegram": OfficialAppEntry(
        alias="telegram",
        display_name="Telegram Desktop",
        winget_id="Telegram.TelegramDesktop",
        publisher="Telegram FZ-LLC",
        official_url="https://desktop.telegram.org/",
        check_paths=[r"%APPDATA%\Telegram Desktop\Telegram.exe"],
        process_names=["Telegram.exe"],
    ),
    "notion": OfficialAppEntry(
        alias="notion",
        display_name="Notion",
        winget_id="Notion.Notion",
        publisher="Notion Labs, Inc.",
        official_url="https://www.notion.so/desktop",
        check_paths=[r"%LOCALAPPDATA%\Programs\Notion\Notion.exe"],
        process_names=["Notion.exe"],
    ),
    "vscode": OfficialAppEntry(
        alias="vscode",
        display_name="Visual Studio Code",
        winget_id="Microsoft.VisualStudioCode",
        publisher="Microsoft Corporation",
        official_url="https://code.visualstudio.com/",
        check_paths=[
            r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
            r"%ProgramFiles%\Microsoft VS Code\Code.exe",
        ],
        process_names=["Code.exe"],
    ),
    "chrome": OfficialAppEntry(
        alias="chrome",
        display_name="Google Chrome",
        winget_id="Google.Chrome",
        publisher="Google LLC",
        official_url="https://www.google.com/chrome/",
        check_paths=[
            r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
        ],
        process_names=["chrome.exe"],
    ),
    "firefox": OfficialAppEntry(
        alias="firefox",
        display_name="Mozilla Firefox",
        winget_id="Mozilla.Firefox",
        publisher="Mozilla",
        official_url="https://www.mozilla.org/firefox/",
        check_paths=[
            r"%ProgramFiles%\Mozilla Firefox\firefox.exe",
            r"%ProgramFiles(x86)%\Mozilla Firefox\firefox.exe",
        ],
        process_names=["firefox.exe"],
    ),
    "zoom": OfficialAppEntry(
        alias="zoom",
        display_name="Zoom Workplace",
        winget_id="Zoom.Zoom",
        publisher="Zoom Video Communications, Inc.",
        official_url="https://zoom.us/download",
        check_paths=[r"%APPDATA%\Zoom\bin\Zoom.exe"],
        process_names=["Zoom.exe"],
    ),
    "obsidian": OfficialAppEntry(
        alias="obsidian",
        display_name="Obsidian",
        winget_id="Obsidian.Obsidian",
        publisher="Obsidian",
        official_url="https://obsidian.md/download",
        check_paths=[r"%LOCALAPPDATA%\Programs\Obsidian\Obsidian.exe"],
        process_names=["Obsidian.exe"],
    ),
    "7zip": OfficialAppEntry(
        alias="7zip",
        display_name="7-Zip",
        winget_id="7zip.7zip",
        publisher="Igor Pavlov",
        official_url="https://www.7-zip.org/",
        check_paths=[
            r"%ProgramFiles%\7-Zip\7zFM.exe",
            r"%ProgramFiles(x86)%\7-Zip\7zFM.exe",
        ],
        process_names=["7zFM.exe"],
    ),
    "notepad++": OfficialAppEntry(
        alias="notepad++",
        display_name="Notepad++",
        winget_id="Notepad++.Notepad++",
        publisher="Don Ho",
        official_url="https://notepad-plus-plus.org/downloads/",
        check_paths=[
            r"%ProgramFiles%\Notepad++\notepad++.exe",
            r"%ProgramFiles(x86)%\Notepad++\notepad++.exe",
        ],
        process_names=["notepad++.exe"],
    ),
    "obs": OfficialAppEntry(
        alias="obs",
        display_name="OBS Studio",
        winget_id="OBSProject.OBSStudio",
        publisher="OBS Project",
        official_url="https://obsproject.com/",
        check_paths=[r"%ProgramFiles%\obs-studio\bin\64bit\obs64.exe"],
        process_names=["obs64.exe"],
    ),
    "postman": OfficialAppEntry(
        alias="postman",
        display_name="Postman",
        winget_id="Postman.Postman",
        publisher="Postman, Inc.",
        official_url="https://www.postman.com/downloads/",
        check_paths=[r"%LOCALAPPDATA%\Postman\Postman.exe"],
        process_names=["Postman.exe"],
    ),
}


def normalize_catalog_key(app_name: str) -> str:
    cleaned = re.sub(r"\s+", " ", app_name.strip().casefold())
    return _ALIAS_NORMALIZATION.get(cleaned, cleaned)


def is_prohibited_software_name(app_name: str) -> bool:
    key = normalize_catalog_key(app_name)
    if not key:
        return True
    if key in PROHIBITED_DOWNLOAD_NAMES:
        return True
    return any(sep in key for sep in ("/", "\\", ";", "&", "|", "`", "$", "..")) or not _SAFE_APP_NAME_RE.match(
        app_name.strip()
    )


def resolve_catalog_entry(app_name: str, config: Any | None = None) -> OfficialAppEntry | None:
    """Resolve an official catalog entry from `config.security.allowed_applications` or defaults."""
    key = normalize_catalog_key(app_name)
    if not key:
        return None

    base = DEFAULT_OFFICIAL_APP_CATALOG.get(key)
    spec = config.security.get_application(key) if config is not None and hasattr(config, "security") else None
    if spec is not None and getattr(spec, "winget_id", None):
        return OfficialAppEntry(
            alias=spec.alias,
            display_name=base.display_name if base else spec.alias.title(),
            winget_id=str(spec.winget_id),
            publisher=base.publisher if base else "Verified winget publisher",
            official_url=str(getattr(spec, "official_url", None) or (base.official_url if base else "")),
            check_paths=[spec.executable, *(base.check_paths if base else [])],
            process_names=list(spec.process_names or (base.process_names if base else [])),
        )
    return base


def _check_executable_candidate(raw: str) -> str | None:
    expanded = os.path.expandvars(raw.strip())
    if not expanded:
        return None
    p = Path(expanded)
    if p.is_absolute():
        return str(p) if p.is_file() else None
    return shutil.which(expanded)


def is_application_installed(app_name: str, config: Any | None = None) -> tuple[bool, str | None]:
    """Check whether an application appears installed via allowlist config, catalog paths, or PATH."""
    key = normalize_catalog_key(app_name)
    if not key:
        return False, None

    spec = config.security.get_application(key) if config is not None and hasattr(config, "security") else None
    if spec is not None:
        found = _check_executable_candidate(spec.executable)
        if found:
            return True, found

    entry = resolve_catalog_entry(key, config=config)
    if entry is not None:
        for candidate in entry.check_paths:
            found = _check_executable_candidate(candidate)
            if found:
                return True, found

    found_on_path = shutil.which(key) or shutil.which(f"{key}.exe")
    if found_on_path:
        return True, found_on_path
    return False, None


def _is_winget_available() -> bool:
    return shutil.which("winget") is not None


def _winget_show(package_id: str) -> dict[str, str] | None:
    """Query Microsoft winget official repository metadata for an exact package ID."""
    if not _WINGET_ID_RE.match(package_id) or not _is_winget_available():
        return None
    completed = subprocess.run(
        [
            "winget",
            "show",
            "--id",
            package_id,
            "--exact",
            "--source",
            "winget",
            "--accept-source-agreements",
        ],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        return None
    output = completed.stdout or ""
    info: dict[str, str] = {"package_id": package_id}
    found_match = re.search(r"^Found\s+(.+?)\s+\[([^\]]+)\]", output, re.MULTILINE)
    if found_match:
        info["display_name"] = found_match.group(1).strip()
        info["package_id"] = found_match.group(2).strip()
    for field_name, key in (
        ("Version", "version"),
        ("Publisher", "publisher"),
        ("Homepage", "official_homepage"),
        ("Installer Url", "installer_url"),
    ):
        m = re.search(rf"^{re.escape(field_name)}:\s*(.+)$", output, re.MULTILINE)
        if m:
            info[key] = m.group(1).strip()
    return info if info.get("display_name") or info.get("version") else None


def _winget_search_exact(query: str) -> str | None:
    """Search official winget source and return a package ID only on a clear exact name/id match."""
    cleaned = query.strip()
    if not cleaned or not _is_winget_available():
        return None
    completed = subprocess.run(
        [
            "winget",
            "search",
            "--name",
            cleaned,
            "--source",
            "winget",
            "--count",
            "5",
            "--accept-source-agreements",
        ],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        return None
    lines = (completed.stdout or "").splitlines()
    sep_idx = next((i for i, line in enumerate(lines) if set(line.strip()) == {"-"}), -1)
    if sep_idx == -1:
        return None
    q_low = cleaned.casefold()
    candidates: list[tuple[str, str]] = []
    for line in lines[sep_idx + 1 :]:
        row = line.strip()
        if not row:
            continue
        cols = re.split(r"\s{2,}", row)
        if len(cols) < 2:
            continue
        name, pkg_id = cols[0].strip(), cols[1].strip()
        if _WINGET_ID_RE.match(pkg_id):
            candidates.append((name, pkg_id))
    for name, pkg_id in candidates:
        if name.casefold() == q_low or pkg_id.casefold() == q_low:
            return pkg_id
    return candidates[0][1] if len(candidates) == 1 else None


def _run_winget_download(
    package_id: str,
    download_dir: Path,
    *,
    install: bool = False,
    timeout: float = 170.0,
) -> subprocess.CompletedProcess[str]:
    if not _WINGET_ID_RE.match(package_id):
        raise ValueError(f"Invalid winget package ID: '{package_id}'.")
    if install:
        argv = [
            "winget",
            "install",
            "--id",
            package_id,
            "--exact",
            "--source",
            "winget",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ]
    else:
        argv = [
            "winget",
            "download",
            "--id",
            package_id,
            "--exact",
            "--source",
            "winget",
            "--download-directory",
            str(download_dir),
            "--accept-package-agreements",
            "--accept-source-agreements",
        ]
    return subprocess.run(
        argv,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _safe_download_subdir_name(app_name: str) -> str:
    cleaned = normalize_catalog_key(app_name)
    safe = re.sub(r"[^a-z0-9._+-]+", "_", cleaned).strip("._")
    return safe or "app"


def build_download_confirmation_message(
    *,
    app_label: str,
    package_id: str | None,
    publisher: str | None = None,
    official_homepage: str | None = None,
    download_rel_dir: str = "workspace/downloads",
    install: bool = False,
) -> str:
    verb = "tải và cài đặt" if install else "tải bộ cài chính thức"
    details: list[str] = []
    if package_id:
        details.append(f"ID: {package_id}")
    if publisher:
        details.append(f"Nhà phát hành: {publisher}")
    if official_homepage:
        details.append(f"Trang chủ: {official_homepage}")
    meta = f" ({', '.join(details)})" if details else ""
    dest = "" if install else f" về {download_rel_dir}/"
    return f"Ứng dụng '{app_label}' chưa có trên máy. Bạn có muốn {verb}{meta}{dest} không?"


class LookupOfficialAppInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(
        description="Application name or alias to check locally and in the official Windows winget catalog (e.g. spotify, vlc, notion, telegram)."
    )


class LookupOfficialAppOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    installed: bool
    installed_path: str | None = None
    official_found: bool
    package_id: str | None = None
    display_name: str | None = None
    publisher: str | None = None
    version: str | None = None
    official_homepage: str | None = None
    winget_available: bool
    message: str


class DownloadOfficialAppInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(
        description="Application name or alias to download from its verified official source."
    )
    package_id: str | None = Field(
        default=None,
        description="Optional verified winget package ID returned by lookup_official_application.",
    )
    install: bool = Field(
        default=False,
        description="If true, install via winget after user approval; otherwise download the official installer into workspace/downloads/<app>/.",
    )


class DownloadOfficialAppOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str
    package_id: str | None = None
    display_name: str | None = None
    publisher: str | None = None
    version: str | None = None
    official_homepage: str | None = None
    mode: str
    succeeded: bool
    download_dir: str | None = None
    downloaded_files: list[dict[str, Any]] = Field(default_factory=list)
    verified_on_disk: bool = False
    message: str


def _lookup_official_application(
    args: LookupOfficialAppInput, ctx: ToolContext
) -> tuple[LookupOfficialAppOutput, list[ArtifactRef], bool]:
    raw_name = args.app_name.strip()
    if is_prohibited_software_name(raw_name):
        raise PermissionError(f"Lookup/download for prohibited software name '{raw_name}' is denied.")

    installed, installed_path = is_application_installed(raw_name, ctx.config)
    entry = resolve_catalog_entry(raw_name, ctx.config)
    winget_ok = _is_winget_available()

    pkg_id = entry.winget_id if entry else None
    meta: dict[str, str] | None = None
    if pkg_id and winget_ok:
        meta = _winget_show(pkg_id)
    elif not pkg_id and winget_ok:
        guessed_id = _winget_search_exact(raw_name)
        if guessed_id:
            pkg_id = guessed_id
            meta = _winget_show(guessed_id)

    official_found = bool(meta or entry)
    display_name = (meta or {}).get("display_name") or (entry.display_name if entry else None)
    publisher = (meta or {}).get("publisher") or (entry.publisher if entry else None)
    version = (meta or {}).get("version")
    homepage = (meta or {}).get("official_homepage") or (entry.official_url if entry else None)

    if installed:
        msg = f"Application '{raw_name}' is already installed at '{installed_path}'."
    elif official_found:
        msg = build_download_confirmation_message(
            app_label=display_name or raw_name,
            package_id=pkg_id,
            publisher=publisher,
            official_homepage=homepage,
            download_rel_dir=f"workspace/downloads/{_safe_download_subdir_name(raw_name)}",
        )
    else:
        msg = (
            f"Ứng dụng '{raw_name}' chưa có trên máy và không tìm thấy gói chính thức xác thực trên winget."
        )

    return (
        LookupOfficialAppOutput(
            app_name=normalize_catalog_key(raw_name),
            installed=installed,
            installed_path=installed_path,
            official_found=official_found,
            package_id=pkg_id,
            display_name=display_name,
            publisher=publisher,
            version=version,
            official_homepage=homepage,
            winget_available=winget_ok,
            message=msg,
        ),
        [],
        False,
    )


def _download_official_application(
    args: DownloadOfficialAppInput, ctx: ToolContext
) -> tuple[DownloadOfficialAppOutput, list[ArtifactRef], bool]:
    raw_name = args.app_name.strip()
    if is_prohibited_software_name(raw_name):
        raise PermissionError(f"Downloading prohibited software '{raw_name}' is denied by policy.")

    entry = resolve_catalog_entry(raw_name, ctx.config)
    pkg_id = (args.package_id or "").strip() or (entry.winget_id if entry else "")
    if not pkg_id:
        raise FileNotFoundError(
            f"No verified official winget package ID found for '{raw_name}'."
        )
    if not _WINGET_ID_RE.match(pkg_id):
        raise PermissionError(f"Invalid winget package ID '{pkg_id}'.")

    if not _is_winget_available():
        return (
            DownloadOfficialAppOutput(
                app_name=normalize_catalog_key(raw_name),
                package_id=pkg_id,
                display_name=entry.display_name if entry else raw_name,
                publisher=entry.publisher if entry else None,
                official_homepage=entry.official_url if entry else None,
                mode="install" if args.install else "download",
                succeeded=False,
                verified_on_disk=False,
                message="Không thể tải vì công cụ chính thức `winget` chưa có sẵn trên máy.",
            ),
            [],
            False,
        )

    meta = _winget_show(pkg_id)
    display_name = (meta or {}).get("display_name") or (entry.display_name if entry else raw_name)
    publisher = (meta or {}).get("publisher") or (entry.publisher if entry else None)
    version = (meta or {}).get("version")
    homepage = (meta or {}).get("official_homepage") or (entry.official_url if entry else None)

    safe_sub = _safe_download_subdir_name(raw_name)
    rel_dir = f"downloads/{safe_sub}"
    validator = WorkspacePathValidator(ctx.workspace_root)
    target_dir = validator.validate(rel_dir, allow_root=False)
    if not args.install:
        target_dir.mkdir(parents=True, exist_ok=True)

    completed = _run_winget_download(
        pkg_id,
        target_dir,
        install=args.install,
        timeout=170.0,
    )

    if args.install:
        ok = completed.returncode == 0
        tail = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()[-500:]
        msg = (
            f"Đã cài đặt chính thức '{display_name}' ({pkg_id})."
            if ok
            else f"Cài đặt '{display_name}' ({pkg_id}) thất bại (exit={completed.returncode}): {tail}"
        )
        return (
            DownloadOfficialAppOutput(
                app_name=normalize_catalog_key(raw_name),
                package_id=pkg_id,
                display_name=display_name,
                publisher=publisher,
                version=version,
                official_homepage=homepage,
                mode="install",
                succeeded=ok,
                download_dir=None,
                downloaded_files=[],
                verified_on_disk=False,
                message=msg,
            ),
            [],
            False,
        )

    files_info: list[dict[str, Any]] = []
    artifacts: list[ArtifactRef] = []
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file():
            continue
        size = p.stat().st_size
        if size <= 0:
            continue
        info: dict[str, Any] = {
            "name": p.name,
            "path": str(p),
            "relative_path": validator.to_relative(p),
            "size_bytes": size,
        }
        if ctx.artifact_store is not None:
            ref = ctx.artifact_store.register_existing_file(
                task_id=ctx.task_id,
                path=p,
                artifact_type="official_installer",
                mime_type="application/octet-stream",
            )
            info["sha256"] = ref.sha256
            artifacts.append(ref)
        files_info.append(info)

    verified = bool(files_info)
    ok = completed.returncode == 0 and verified
    if ok:
        file_summary = ", ".join(f"{f['name']} ({f['size_bytes']:,} B)" for f in files_info)
        msg = (
            f"Đã tải bản chính thức của '{display_name}' ({pkg_id}, phiên bản {version or 'mới nhất'}) "
            f"từ nguồn winget chính thức vào `{rel_dir}/`: {file_summary}."
        )
    else:
        tail = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()[-500:]
        msg = (
            f"Tải bản chính thức '{display_name}' ({pkg_id}) thất bại "
            f"(exit={completed.returncode}, verified_on_disk={verified}): {tail}"
        )

    return (
        DownloadOfficialAppOutput(
            app_name=normalize_catalog_key(raw_name),
            package_id=pkg_id,
            display_name=display_name,
            publisher=publisher,
            version=version,
            official_homepage=homepage,
            mode="download",
            succeeded=ok,
            download_dir=str(target_dir),
            downloaded_files=files_info,
            verified_on_disk=verified,
            message=msg,
        ),
        artifacts,
        False,
    )


def build_app_installer_tools(default_timeout: float = 30.0) -> list[BaseTool]:
    """Return official Windows app lookup and user-approved installer download tools."""
    return [
        BaseTool(
            name="lookup_official_application",
            description=(
                "Check if a desktop application is installed locally; if missing, look up its "
                "verified official package ID, publisher, version, and homepage via winget."
            ),
            input_schema=LookupOfficialAppInput,
            output_schema=LookupOfficialAppOutput,
            category=ToolCategory.DESKTOP,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=max(default_timeout, 30.0),
            handler=_lookup_official_application,  # type: ignore[arg-type]
            idempotent=True,
            keywords=[
                "lookup", "missing", "download", "install", "official", "winget",
                "tải", "cài", "cài đặt", "chính thức", "chưa có", "chưa cài", "app", "application", "ứng dụng",
            ],
        ),
        BaseTool(
            name="download_official_application",
            description=(
                "Download (or optionally install) an official verified Windows application package "
                "from the Microsoft winget repository after mandatory human approval."
            ),
            input_schema=DownloadOfficialAppInput,
            output_schema=DownloadOfficialAppOutput,
            category=ToolCategory.DESKTOP,
            risk_level=RiskLevel.HIGH,
            required_permissions=[PermissionCategory.EXTERNAL_SIDE_EFFECT],
            timeout_seconds=180.0,
            handler=_download_official_application,  # type: ignore[arg-type]
            idempotent=False,
            keywords=[
                "download", "install", "official", "installer", "winget",
                "tải", "tải về", "cài", "cài đặt", "bản chính thức", "app", "application", "ứng dụng",
            ],
        ),
    ]


def register_app_installer_tools(registry: Any, default_timeout: float = 30.0) -> None:
    for tool in build_app_installer_tools(default_timeout=default_timeout):
        registry.register(tool)
