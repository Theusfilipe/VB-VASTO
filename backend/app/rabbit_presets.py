import json
import os
import tempfile
from pathlib import Path
from typing import Generic, TypeVar
from uuid import UUID

from pydantic import ValidationError

from backend.app.schemas import BrainPreset, PhysiologyPreset, RabbitProfile


class PresetStorageError(RuntimeError):
    pass


Profile = TypeVar("Profile", bound=RabbitProfile | PhysiologyPreset | BrainPreset)


class JsonPresetStore(Generic[Profile]):
    """Persist validated, UUID-named profiles separately from PPO checkpoints."""

    def __init__(
        self, models_directory: Path, directory: str, model: type[Profile], label: str,
    ) -> None:
        self.directory = models_directory / directory
        self.model = model
        self.label = label

    def _check_directory(self) -> None:
        if self.directory.is_symlink() or (
            self.directory.exists() and not self.directory.is_dir()
        ):
            raise PresetStorageError(f"{self.label} preset storage must be a regular directory")

    def list(self) -> tuple[Profile, ...]:
        self._check_directory()
        if not self.directory.exists():
            return ()
        try:
            paths = sorted(self.directory.glob("*.json"))
            return tuple(self._read(path) for path in paths)
        except (OSError, ValueError, ValidationError) as error:
            raise PresetStorageError(f"Could not read {self.label.lower()} presets: {error}") from error

    def get(self, identifier: UUID) -> Profile:
        self._check_directory()
        path = self.directory / f"{identifier}.json"
        try:
            return self._read(path)
        except FileNotFoundError as error:
            raise LookupError(f"{self.label} preset not found") from error
        except (OSError, ValueError, ValidationError) as error:
            raise PresetStorageError(f"Could not read {self.label.lower()} preset: {error}") from error

    def save(self, profile: Profile, *, create_only: bool = False) -> Profile:
        try:
            self._check_directory()
            self.directory.mkdir(parents=True, exist_ok=True)
            self._check_directory()
            path = self.directory / f"{profile.identifier}.json"
            if create_only and path.exists():
                raise FileExistsError(f"{self.label} preset {profile.identifier} already exists")
            temporary_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.directory,
                    prefix=".preset-", suffix=".tmp", delete=False,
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
            raise PresetStorageError(f"Could not save {self.label.lower()} preset: {error}") from error

    def delete(self, identifier: UUID) -> None:
        self._check_directory()
        path = self.directory / f"{identifier}.json"
        try:
            if path.is_symlink():
                raise PresetStorageError("Cannot delete a preset through a symbolic link")
            path.unlink()
        except FileNotFoundError as error:
            raise LookupError(f"{self.label} preset not found") from error
        except OSError as error:
            raise PresetStorageError(f"Could not delete {self.label.lower()} preset: {error}") from error

    def _read(self, path: Path) -> Profile:
        if path.is_symlink():
            raise ValueError(f"Preset file must not be a symbolic link: {path.name}")
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
        profile = self.model.model_validate(value)
        if path.stem != str(profile.identifier):
            raise ValueError(f"Preset identifier does not match its filename: {path.name}")
        return profile


class RabbitPresetStore(JsonPresetStore[RabbitProfile]):
    def __init__(self, models_directory: Path) -> None:
        super().__init__(models_directory, "rabbit-presets", RabbitProfile, "Rabbit")
