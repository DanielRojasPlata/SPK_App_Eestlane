import json
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from google import genai
from google.genai import types

LESSONS_DIR = Path("Archives/Audio")               # Tus archivos .json
AUDIO_DIR = Path("Lessons")                        # Aquí se guardan los .mp3
TRANSCRIPTS_DIR = Path("Archives/Transcriptions")  # Tus archivos .xml / .txt
CATALOG_PATH = Path("catalog.json")

MODEL_NAME = "gemini-3.8-flash-lite-tts"
VOICE_A = "Kore"   # Voz natural para Hablante A
VOICE_B = "Charon"   # Voz natural para Hablante B


def parse_audio_mime_type(mime_type: str) -> dict[str, int]:
    bits_per_sample = 16
    rate = 24000
    for param in mime_type.split(";"):
        param = param.strip()
        if param.lower().startswith("rate="):
            try:
                rate = int(param.split("=", 1)[1])
            except (ValueError, IndexError):
                pass
        elif param.startswith("audio/L"):
            try:
                bits_per_sample = int(param.split("L", 1)[1])
            except (ValueError, IndexError):
                pass
    return {"bits_per_sample": bits_per_sample, "rate": rate}


def pcm_to_wav(audio_data: bytes, mime_type: str) -> bytes:
    params = parse_audio_mime_type(mime_type)
    bits_per_sample = params["bits_per_sample"]
    sample_rate = params["rate"]
    num_channels = 1
    data_size = len(audio_data)
    block_align = num_channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    chunk_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + audio_data


def synthesize_batch(client: genai.Client, texts: list[str], voice_name: str, style: str, out_wav: Path):
    """Sintetiza todas las frases de un hablante en UNA sola llamada a Gemini TTS."""
    # Usamos varias pausas seguidas para facilitar el corte exacto entre turnos
    separator = " <short pause> <short pause> <short pause> "
    full_text = separator.join(texts)

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=full_text,
                    speech_metadata=types.SpeechMetadata(style=f"Style: {style}"),
                )
            ],
        )
    ]
    config = types.GenerateContentConfig(
        temperature=1,
        response_modalities=["audio"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
    )

    for attempt in range(3):
        try:
            audio_data = bytearray()
            mime_type = "audio/L16;rate=24000"
            for chunk in client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            ):
                if chunk.parts and chunk.parts[0].inline_data and chunk.parts[0].inline_data.data:
                    inline_data = chunk.parts[0].inline_data
                    audio_data.extend(inline_data.data)
                    if inline_data.mime_type:
                        mime_type = inline_data.mime_type
            out_wav.write_bytes(pcm_to_wav(bytes(audio_data), mime_type))
            return
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print("Límite alcanzado, esperando 25s para reintentar...")
                time.sleep(25)
            else:
                raise
    raise RuntimeError(f"No se pudo sintetizar el lote de {voice_name}")


def split_wav_by_silence(wav_path: Path, expected_count: int, out_dir: Path, prefix: str) -> list[Path]:
    """Detecta silencios largos con ffmpeg para separar cada frase del lote."""
    if expected_count <= 1:
        return [wav_path]

    # Buscar pausas >= 0.7s (ajustable según la pausa del modelo)
    result = subprocess.run(
        [
            "ffmpeg", "-i", str(wav_path),
            "-af", "silencedetect=noise=-35dB:d=0.7",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    starts = [float(x) for x in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
    silences = [(s, e) for s, e in zip(starts, ends)]

    # Si detecta menos cortes que frases esperadas, baja el umbral de duración a 0.45s
    if len(silences) < expected_count - 1:
        result = subprocess.run(
            [
                "ffmpeg", "-i", str(wav_path),
                "-af", "silencedetect=noise=-32dB:d=0.45",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
        )
        starts = [float(x) for x in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
        ends = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
        silences = [(s, e) for s, e in zip(starts, ends)]

    if len(silences) < expected_count - 1:
        return []

    # Elige los (expected_count - 1) silencios más largos como puntos de corte
    top_silences = sorted(silences, key=lambda x: (x[1] - x[0]), reverse=True)[: expected_count - 1]
    cut_points = sorted([(s + e) / 2.0 for s, e in top_silences])

    # Obtener duración total
    dur_res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    total_dur = float(dur_res.stdout.strip())
    boundaries = [0.0] + cut_points + [total_dur]

    segments = []
    for i in range(len(boundaries) - 1):
        seg_path = out_dir / f"{prefix}_{i:03d}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(wav_path),
                "-ss", f"{boundaries[i]:.3f}",
                "-to", f"{boundaries[i+1]:.3f}",
                "-c", "copy",
                str(seg_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        segments.append(seg_path)
    return segments


def convert_to_mp3(input_wav: Path, output_mp3: Path, speaking_rate: float):
    rate = max(0.5, min(1.5, float(speaking_rate)))
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(input_wav),
            "-filter:a", f"atempo={rate:.2f}",
            "-codec:a", "libmp3lame", "-qscale:a", "4",
            str(output_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def generate_audio_for_lesson(client: genai.Client, lesson: dict, mp3_path: Path):
    settings = lesson.get("audio_settings", {})
    speaking_rate = settings.get("speaking_rate", 0.85)
    base_style = settings.get(
        "style_prompt",
        "Pronunciación clara en danés, pausas breves y ritmo pausado ideal para estudiantes.",
    )
    tone_a = settings.get("speaker_a_tone", "Cálido, paciente y claro")
    tone_b = settings.get("speaker_b_tone", "Amable, natural y pausado")

    dialogue = lesson.get("dialogue", [])
    turns_a = [t["target"].strip() for t in dialogue if str(t.get("speaker", "A")).upper() == "A" and t.get("target")]
    turns_b = [t["target"].strip() for t in dialogue if str(t.get("speaker", "A")).upper() != "A" and t.get("target")]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        wav_a = tmp / "all_a.wav"
        wav_b = tmp / "all_b.wav"

        print(f"  -> Llamada 1/2: sintetizando {len(turns_a)} turnos de A ({VOICE_A})...")
        synthesize_batch(client, turns_a, VOICE_A, f"{base_style} {tone_a}", wav_a)

        time.sleep(2)  # Breve pausa antes de la 2da llamada

        print(f"  -> Llamada 2/2: sintetizando {len(turns_b)} turnos de B ({VOICE_B})...")
        synthesize_batch(client, turns_b, VOICE_B, f"{base_style} {tone_b}", wav_b)

        segs_a = split_wav_by_silence(wav_a, len(turns_a), tmp, "a")
        segs_b = split_wav_by_silence(wav_b, len(turns_b), tmp, "b")

        final_wav = tmp / "final.wav"
        if segs_a and segs_b and len(segs_a) == len(turns_a) and len(segs_b) == len(turns_b):
            # Intercala A y B en el orden exacto del diálogo
            silence_wav = tmp / "pause.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                    "-t", "0.35", str(silence_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            concat_list = tmp / "concat.txt"
            idx_a = idx_b = 0
            lines = []
            for t in dialogue:
                if not t.get("target"):
                    continue
                if str(t.get("speaker", "A")).upper() == "A":
                    lines.append(f"file '{segs_a[idx_a].resolve()}'")
                    idx_a += 1
                else:
                    lines.append(f"file '{segs_b[idx_b].resolve()}'")
                    idx_b += 1
                lines.append(f"file '{silence_wav.resolve()}'")
            concat_list.write_text("\n".join(lines), encoding="utf-8")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(final_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            print("  -> Aviso: no se pudieron alinear todos los cortes por silencio; uniendo bloque A + B.")
            concat_list = tmp / "concat_fb.txt"
            concat_list.write_text(f"file '{wav_a.resolve()}'\nfile '{wav_b.resolve()}'\n", encoding="utf-8")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(final_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        convert_to_mp3(final_wav, mp3_path, speaking_rate=speaking_rate)


def update_catalog():
    items = []
    for json_file in sorted(LESSONS_DIR.glob("*.json")):
        lesson = json.loads(json_file.read_text(encoding="utf-8"))
        stem = json_file.stem
        mp3_file = AUDIO_DIR / f"{stem}.mp3"
        xml_file = TRANSCRIPTS_DIR / f"{stem}.xml"
        txt_file = TRANSCRIPTS_DIR / f"{stem}.txt"
        transcript_url = None
        if xml_file.exists():
            transcript_url = f"Archives/Transcriptions/{xml_file.name}"
        elif txt_file.exists():
            transcript_url = f"Archives/Transcriptions/{txt_file.name}"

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
            "transcript_url": transcript_url,
        })

    CATALOG_PATH.write_text(
        json.dumps({"lessons": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    AUDIO_DIR.mkdir(exist_ok=True)
    client = genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY"),
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    for json_file in sorted(LESSONS_DIR.glob("*.json")):
        mp3_path = AUDIO_DIR / f"{json_file.stem}.mp3"
        if mp3_path.exists():
            continue
        print(f"Generando audio con Gemini TTS (2 voces) para {json_file.name}...")
        lesson = json.loads(json_file.read_text(encoding="utf-8"))
        generate_audio_for_lesson(client, lesson, mp3_path)

    update_catalog()
    print("Catálogo actualizado.")


if __name__ == "__main__":
    main()
