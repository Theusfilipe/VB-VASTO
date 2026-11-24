import json
import os
import tempfile
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError

from backend.app.schemas import RabbitProfile


class PresetStorageError(RuntimeError):
    pass


class RabbitPresetStore:
    """Persist validated rabbit profiles beside, but separately from, PPO checkpoints."""

    def __init__(self, models_directory: Path) -> None:
        self.directory = models_directory / "rabbit-presets"

    def list(self) -> tuple[RabbitProfile, ...]:
        if not self.directory.exists():
            return ()
        if self.directory.is_symlink() or not self.directory.is_dir():
            raise PresetStorageError("Rabbit preset storage must be a regular directory")
        try:
            paths = sorted(self.directory.glob("*.json"))
            return tuple(self._read(path) for path in paths)
        except (OSError, ValueError, ValidationError) as error:
            raise PresetStorageError(f"Could not read rabbit presets: {error}") from error

    def get(self, identifier: UUID) -> RabbitProfile:
        path = self.directory / f"{identifier}.json"
        try:
            return self._read(path)
        except FileNotFoundError as error:
            raise LookupError("Rabbit preset not found") from error
        except (OSError, ValueError, ValidationError) as error:
            raise PresetStorageError(f"Could not read rabbit preset: {error}") from error

    def save(self, profile: RabbitProfile, *, create_only: bool = False) -> RabbitProfile:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            if self.directory.is_symlink():
                raise PresetStorageError("Rabbit preset storage cannot be a symbolic link")
            path = self.directory / f"{profile.identifier}.json"
            if create_only and path.exists():
                raise FileExistsError(f"Rabbit preset {profile.identifier} already exists")
            temporary_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.directory,
                    prefix=".rabbit-preset-", suffix=".tmp", delete=False,
                ) as temporary:
                    temporary_path = temporary.name
                    temporary.write(profile.model_dump_json(indent=2))
                    temporary.write("\n")
                os.replace(temporary_path, path)
            finally:
                if temporary_path and os.path.exists(temporary_path):
                    os.unlink(temporary_path)
            return profile
        except PresetStorageError:
            raise
        except OSError as error:
            raise PresetStorageError(f"Could not save rabbit preset: {error}") from error

    def delete(self, identifier: UUID) -> None:
        path = self.directory / f"{identifier}.json"
        try:
            if path.is_symlink():
                raise PresetStorageError("Cannot delete a rabbit preset through a symbolic link")
            path.unlink()
        except FileNotFoundError as error:
            raise LookupError("Rabbit preset not found") from error
        except OSError as error:
            raise PresetStorageError(f"Could not delete rabbit preset: {error}") from error

    @staticmethod
    def _read(path: Path) -> RabbitProfile:
        if path.is_symlink():
            raise ValueError(f"Preset file must not be a symbolic link: {path.name}")
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
        profile = RabbitProfile.model_validate(value)
        if path.stem != str(profile.identifier):
            raise ValueError(f"Preset identifier does not match its filename: {path.name}")
        return profile
