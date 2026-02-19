from pathlib import Path
import whisper


AUDIO_EXTS = {".mp3", ".mp4", ".wav", ".m4a", ".aac", ".flac"}


def transcribe_file(model, audio_path: Path, output_path: Path):
    print(f"Transcribing: {audio_path.name}")
    result = model.transcribe(str(audio_path))
    output_path.write_text(result["text"], encoding="utf-8")
    print(f"Saved: {output_path}")


def main():
    audio_dir = Path("data/podcasts")
    model = whisper.load_model("base")

    audio_files = [p for p in audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS]
    if not audio_files:
        print("No audio files found in data/podcasts")
        return

    for audio_file in sorted(audio_files):
        out_txt = audio_file.with_suffix(".txt")
        if out_txt.exists():
            print(f"Skipping (already exists): {out_txt.name}")
            continue
        transcribe_file(model, audio_file, out_txt)


if __name__ == "__main__":
    main()
