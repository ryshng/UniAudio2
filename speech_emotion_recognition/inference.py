import librosa
import numpy as np
import torch
import torchaudio
from transformers import AutoConfig, Wav2Vec2Processor

from .model import Wav2Vec2ForSpeechClassification


class SpeechRecognitionInference:
    """Clasifica audios con el checkpoint local y el preprocesamiento de EmoMatch."""
    AUDIO_CUT = 4

    def __init__(self, model_path: str, truncate_audio: bool = False):
        """Carga el checkpoint; truncate_audio limita la señal a cuatro segundos."""
        self.truncate_audio = truncate_audio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(self.device)
        self._load_model(model_path=model_path)
        print("model loaded")
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self, model_path: str) -> Wav2Vec2ForSpeechClassification:
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.processor = Wav2Vec2Processor.from_pretrained(
            model_path, local_files_only=True,
        )
        self.model = Wav2Vec2ForSpeechClassification.from_pretrained(
            model_path, config=self.config, local_files_only=True, use_safetensors=True
        )

    def _load_audio(self, audio_path: str) -> np.ndarray:
        """Convierte a mono, remuestrea y, opcionalmente, recorta a cuatro segundos."""
        target_sampling_rate = self.processor.feature_extractor.sampling_rate
        try:
            speech_array, sampling_rate = torchaudio.load(audio_path)
            speech_array = speech_array.mean(dim=0)
            speech = torchaudio.transforms.Resample(
                sampling_rate, target_sampling_rate,
            )(speech_array).numpy()
        except Exception:
            try:
                speech, _ = librosa.load(audio_path, sr=target_sampling_rate)
            except Exception as error:
                raise RuntimeError(f"No se pudo cargar el audio: {audio_path}") from error

        if self.truncate_audio:
            speech = speech[:target_sampling_rate * self.AUDIO_CUT]
        if speech.size == 0:
            raise ValueError(f"El audio está vacío: {audio_path}")
        return speech

    @torch.inference_mode()
    def predict(
        self,
        audio_path: list[str],
        batch_size: int = 8,
    ) -> list[dict]:
        """Devuelve etiqueta y confianza softmax por audio, en el mismo orden.

        Para un único audio se pasa una lista con una ruta: ["audio.wav"].
        Las etiquetas proceden de id2label del checkpoint. Los audios se cargan
        por lotes; cualquier error de lectura interrumpe la predicción.
        """
        if batch_size <= 0:
            raise ValueError("batch_size debe ser positivo.")
        paths = audio_path
        predictions = []
        for start in range(0, len(paths), batch_size):
            speech = [self._load_audio(path) for path in paths[start:start + batch_size]]
            features = self.processor(
                speech,
                sampling_rate=self.processor.feature_extractor.sampling_rate,
                return_tensors="pt",
                padding=True,
            )
            input_values = features.input_values.to(self.device)
            attention_mask = features.attention_mask.to(self.device)
            logits = self.model(input_values, attention_mask=attention_mask).logits
            probabilities = torch.softmax(logits, dim=-1)
            confidences, pred_ids = probabilities.max(dim=-1)
            predictions.extend(
                {"predicted_emotion": self.config.id2label[index], "confidence": confidence}
                for index, confidence in zip(pred_ids.cpu().tolist(), confidences.cpu().tolist())
            )

        return predictions
