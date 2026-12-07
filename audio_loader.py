from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EditRequest:
    output_id: str
    target_emotion: str | None
    instruction: str
    reason_path: Path | None = None
    semantic_path: Path | None = None
    wav_path: Path | None = None


@dataclass
class AudioSample:
    source_id: str
    audio_path: Path
    source_emotion: str | None = None
    reason_path: Path | None = None
    semantic_path: Path | None = None
    edits: list[EditRequest] = field(default_factory=list)


class AudioLoader:
    """
    Audio Loader class.
    """

    DATASETS = ["ravdess", "emomatchsp"]

    LABELS_BY_DATASET = {
        "emomatchsp": {
            "Neutro": "neutral", "Alegria": "happy", "Tristeza": "sad",
            "Ira": "angry", "Miedo": "fearful", "Asco": "disgusted",
            "Sorpresa": "surprised",
        },
        "ravdess": {
            "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fearful", "07": "disgusted", "08": "surprised",
        },
    }

    def __init__(self, audio_dir, dataset, *, max_samples=None):
        if dataset not in self.DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset}.")
        if audio_dir is None:
            raise ValueError("audio_dir is required.")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples positive.")
        self.audio_dir = Path(audio_dir)
        self.dataset = dataset
        self.labels = self.LABELS_BY_DATASET[dataset].copy()
        self.max_samples = max_samples
        self.audio_paths = []
        self.samples = []

    def discover_audio(self):
        if not self.audio_dir.is_dir():
            raise ValueError(f"Audio directory does not exist: {self.audio_dir}")
        self.audio_paths = sorted(p for p in self.audio_dir.iterdir()
                                  if p.is_file() and p.suffix.lower() == ".wav")
        return self.audio_paths

    def prepare_samples(self):
        """Selecciona el tipo de dataset a procesar"""
        self.discover_audio()
        if self.dataset == "ravdess":
            samples = self._prepare_ravdess_samples()
        elif self.dataset == "emomatchsp":
            samples = self._prepare_emomatchsp_samples()
        else:
            raise NotImplementedError(f"Sample preparation is not implemented for: {self.dataset}")

        samples = samples[:self.max_samples]
        if not samples:
            raise ValueError("No eligible input samples found.")
        identifiers = [s.source_id.casefold() for s in samples]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate source identifiers.")
        self.samples = samples
        return self.samples

    def _prepare_emomatchsp_samples(self):
        """Selecciona los WAV cuyo segundo campo identifica la emoción neutra."""
        samples = []
        for path in self.audio_paths:
            fields = path.stem.split("_")
            if len(fields) < 3 or fields[1] not in self.labels:
                raise ValueError(f"Invalid EmoMatchSpanishDB filename: {path.name}")
            source_emotion = self.labels[fields[1]]
            if source_emotion != "neutral":
                continue
            edits = [
                EditRequest(f"{path.stem}_{target}", target,
                            f"Make the speech sound {target}")
                for target in self.labels.values() if target != source_emotion
            ]
            samples.append(AudioSample(path.stem, path, source_emotion, edits=edits))
        return samples

    def _prepare_ravdess_samples(self):
        """
        Prepara lista a procesar con las instrucciones de ediciones.
        Se asume que todos los wavs neutrales se encuentran en un unica carpeta.
        """
        samples = []
        for path in self.audio_paths:
            name = path.stem
            edits = [EditRequest(f"{name}_{target}", target, f"Make the speech sound {target}")
                      for target in self.labels.values() if target != "neutral"]
            samples.append(AudioSample(name, path, edits=edits))
        return samples
