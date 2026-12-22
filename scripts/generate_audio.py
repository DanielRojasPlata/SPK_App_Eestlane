import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
import edge_tts

LESSONS_DIR = Path("Archives/Audio")               # Tus archivos .json
AUDIO_DIR = Path("Lessons")                        # Aquí se guardan los .mp3
TRANSCRIPTS_DIR = Path("Archives/Transcriptions")  # Tus archivos .txt
CATALOG_PATH = Path("catalog.json")

# Voces neuronales nativas de estonio (puedes cambiarlas si cambias de idioma)
VOICE_A = "da-DK-ChristelNeural"  # Hablante A (femenina)
VOICE_B = "da-DK-JeppeNeural"  # Hablante B (masculina)


def rate_to_edge_str(speaking_rate: float) -> str:
    """Convierte 0.80 -> '-20%', 1.0 -> '+0%', 1.10 -> '+10%'."""
    pct = int(round((float(speaking_rate) - 1.0) * 100))
    pct = max(-50, min(50, pct))
    return f"{pct:+d}%"


async def synthesize_turn(text: str, voice: str, rate_str: str, out_path: Path):
    fallback_voice = VOICE_B if voice == VOICE_A else VOICE_A
    voices_to_try = [voice, voice, fallback_voice, fallback_voice]

    last_error = None
    for attempt, current_voice in enumerate(voices_to_try, start=1):
        try:
            communicate = edge_tts.Communicate(text=text, voice=current_voice, rate=rate_str)
            await communicate.save(str(out_path))
            return
        except Exception as e:
            last_error = e
            wait = 3 * attempt
            print(f"Fallo intento {attempt} ({current_voice}): {e}. Reintentando en {wait}s...")
            await asyncio.sleep(wait)

    raise RuntimeError(f"No se pudo generar audio para: '{text}'. Último error: {last_error}")

def merge_mp3_with_pauses(turn_files: list[Path], output_mp3: Path, pause_sec: float = 0.4):
    """Une todos los turnos MP3 en un solo archivo con una breve pausa entre cada uno."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        silence_mp3 = tmp / "silence.mp3"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                "-t", str(pause_sec),
                "-q:a", "9", "-acodec", "libmp3lame",
                str(silence_mp3),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        concat_list = tmp / "files.txt"
        lines = []
        for i, f in enumerate(turn_files):
            lines.append(f"file '{f.resolve()}'")
            if i < len(turn_files) - 1:
                lines.append(f"file '{silence_mp3.resolve()}'")
        concat_list.write_text("\n".join(lines), encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c:a", "libmp3lame", "-qscale:a", "4",
                str(output_mp3),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


async def generate_audio_for_lesson(lesson: dict, mp3_path: Path):
    settings = lesson.get("audio_settings", {})
    speaking_rate = settings.get("speaking_rate", 0.85)
    rate_str = rate_to_edge_str(speaking_rate)

    dialogue = lesson.get("dialogue", [])
    if not dialogue:
        print(f"Saltando {mp3_path.name}: no contiene 'dialogue'.")
        return

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        turn_files = []
        for idx, turn in enumerate(dialogue):
            text = turn.get("target", "").strip()
            if not text:
                continue
            speaker = str(turn.get("speaker", "A")).upper()
            voice = VOICE_A if speaker == "A" else VOICE_B
            turn_path = tmp / f"turn_{idx:03d}.mp3"
            await synthesize_turn(text, voice, rate_str, turn_path)
            turn_files.append(turn_path)
            await asyncio.sleep(2.0)

        if turn_files:
            merge_mp3_with_pauses(turn_files, mp3_path, pause_sec=0.4)


def update_catalog():
    items = []
    for json_file in sorted(LESSONS_DIR.glob("*.json")):
        lesson = json.loads(json_file.read_text(encoding="utf-8"))
        stem = json_file.stem
        mp3_file = AUDIO_DIR / f"{stem}.mp3"
        txt_file = TRANSCRIPTS_DIR / f"{stem}.txt"
        items.append({
            "id": stem,
            "day": lesson.get("day"),
            "session": lesson.get("session", "a"),
            "date": lesson.get("date"),
            "island_id": lesson.get("island_id"),
            "title": lesson.get("title"),
            "language": lesson.get("language", "da-DK"),
            "word_count": lesson.get("actual_word_count"),
            "lesson_url": f"Archives/Audio/{json_file.name}",
            "audio_url": f"Lessons/{mp3_file.name}" if mp3_file.exists() else None,
            "transcript_url": f"Archives/Transcriptions/{txt_file.name}" if txt_file.exists() else None,
        })

    CATALOG_PATH.write_text(
        json.dumps({"lessons": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def main():
    AUDIO_DIR.mkdir(exist_ok=True)
    for json_file in sorted(LESSONS_DIR.glob("*.json")):
        mp3_path = AUDIO_DIR / f"{json_file.stem}.mp3"
        if mp3_path.exists():
            continue
        print(f"Generando audio con edge-tts para {json_file.name}...")
        lesson = json.loads(json_file.read_text(encoding="utf-8"))
        await generate_audio_for_lesson(lesson, mp3_path)

    update_catalog()
    print("Catálogo actualizado.")


if __name__ == "__main__":
    asyncio.run(main())
