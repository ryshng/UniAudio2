import argparse
import csv
from pathlib import Path
from speech_emotion_recognition.inference import SpeechRecognitionInference


def postprocess_predictions(audio_paths: list[Path], predictions: list[dict], dataset: str) -> list[dict]:
    if len(audio_paths) != len(predictions):
        raise ValueError("Debe haber una predicciÃ³n por audio.")

    rows = []
    if dataset == "ravdess":
        emotions = {
            "01": "neutrality", "02": "calm", "03": "joy", "04": "sadness",
            "05": "anger", "06": "fear", "07": "disgust", "08": "surprise",
        }
        suffix_emotions = {
            "neutral": "neutrality", "calm": "calm", "happy": "joy",
            "sad": "sadness", "angry": "anger", "fearful": "fear",
            "afraid": "fear", "disgusted": "disgust", "surprised": "surprise",
        }
        for path, prediction in zip(audio_paths, predictions):
            stem = path.stem.lower()
            # El cÃ³digo RAVDESS estÃ¡ en el tercer campo separado por guiones.
            fields = stem.split("_")[0].split("-")
            if len(fields) != 7 or fields[2] not in emotions:
                raise ValueError(f"Nombre RAVDESS no vÃ¡lido: {path.name}")
            emotion = emotions[fields[2]]
            # Los audios generados incluyen la emociÃ³n destino como sufijo.
            suffix = stem.split("_")[-1]
            has_emotion_suffix = "_" in stem
            if has_emotion_suffix:
                if suffix not in suffix_emotions:
                    raise ValueError(f"Sufijo de emociÃ³n desconocido: {path.name}")
                emotion = suffix_emotions[suffix]

            audio_type = "augmentation" if has_emotion_suffix else "original"

            rows.append({
                "audio": path.name,
                "type": audio_type,
                "emotion": emotion,
                "predicted_emotion": prediction["predicted_emotion"],
                "confidence": prediction["confidence"],
            })
    else:
        raise ValueError(f"Dataset no soportado: {dataset}")

    return rows


def main(model_path: Path, audio_dir: Path, dataset: str, output_name: str = "results.csv"):
    if not output_name or Path(output_name).name != output_name:
        raise ValueError("Nombre no vÃ¡lido, solo se acepta nombres de fichero no rutas.")
    output_csv = Path(__file__).resolve().parent / "output" / output_name

    if not model_path.is_dir():
        raise ValueError(f"No existe la carpeta del modelo: {model_path}")
    if not audio_dir.is_dir():
        raise ValueError(f"No existe la carpeta de audios: {audio_dir}")
    audio_paths = sorted(
        path for path in audio_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not audio_paths:
        raise ValueError(f"No se encontraron archivos WAV en {audio_dir}")


    classifier = SpeechRecognitionInference(model_path=str(model_path), truncate_audio=True)
    print("start predict")
    predictions = classifier.predict([str(path) for path in audio_paths])
    print("end predict")
    rows = postprocess_predictions(audio_paths, predictions, dataset)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["audio", "type", "emotion", "predicted_emotion", "confidence"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Resultados guardados en {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasifica las emociones de una carpeta de audios WAV.")
    parser.add_argument("--model_path", type=Path, required=True, help="Carpeta checkpooint modelo.")
    parser.add_argument("--audio_dir", type=Path, required=True, help="Carpeta de audios")
    parser.add_argument("--dataset", type=str.lower, required=True, choices=["ravdess"], help="nombre dataset")
    parser.add_argument("--output", default="results.csv", help="Nombre del CSV prediccion")
    args = parser.parse_args()
    main(args.model_path, args.audio_dir, args.dataset, args.output)
