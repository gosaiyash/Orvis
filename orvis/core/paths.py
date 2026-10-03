import os
from pathlib import Path
import ctypes

class KnownPaths:
    @staticmethod
    def get_windows_known_folder(folder_id: int) -> str | None:
        try:
            buf = ctypes.create_unicode_buffer(260)
            ctypes.windll.shell32.SHGetFolderPathW(None, folder_id, None, 0, buf)
            return buf.value
        except Exception:
            return None

    @classmethod
    def get_desktop(cls) -> Path:
        # CSIDL_DESKTOP = 0
        path = cls.get_windows_known_folder(0)
        if path:
            return Path(path)
        return Path(os.environ.get("USERPROFILE", "")) / "Desktop"

    @classmethod
    def get_documents(cls) -> Path:
        # CSIDL_PERSONAL = 5
        path = cls.get_windows_known_folder(5)
        if path:
            return Path(path)
        return Path(os.environ.get("USERPROFILE", "")) / "Documents"

    @classmethod
    def get_downloads(cls) -> Path:
        # Downloads isn't a CSIDL, but it's usually under USERPROFILE
        # A more robust way in newer Windows involves FOLDERID_Downloads but requires SHGetKnownFolderPath
        # Fallback to USERPROFILE
        return Path(os.environ.get("USERPROFILE", "")) / "Downloads"

    @classmethod
    def resolve_alias(cls, alias: str) -> Path | None:
        a = alias.lower().strip()
        if a == "desktop":
            return cls.get_desktop()
        elif a in ("documents", "my documents"):
            return cls.get_documents()
        elif a == "downloads":
            return cls.get_downloads()
        return None
