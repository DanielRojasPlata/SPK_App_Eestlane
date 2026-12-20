import json
import os
import struct
import subprocess
import time
from pathlib import Path
from google import genai
from google.genai import types

LESSONS_DIR = Path("Archives/Audio")          # Tus archivos .json
AUDIO_DIR = Path("Lessons")                   # Aquí se guardan los .mp3
TRANSCRIPTS_DIR = Path("Archives/Transcriptions")  # Tus archivos .txt
CATALOG_PATH = Path("catalog.json")

MODEL_NAME = "gemini-3.8-flash-lite-tts"
VOICE_A = "Kore"   # Voz para Speaker A
VOICE_B = "Fola"   # Voz para Speaker B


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


def convert_to_mp3(input_wav: Path, output_mp3: Path, speaking_rate: float):
    rate = max(0.5, min(1.5, float(speaking_rate)))
    cmd = [
        "ffmpeg", "-y", "-i", str(input_wav),
        "-filter:a", f"atempo={rate}",
        "-codec:a", "libmp3lame", "-qscale:a", "4",
        str(output_mp3),
    ]
    subprocess.run(cmd, check=True)


def synthesize_turn(client: genai.Client, text: str, voice_name: str, style: str) -> tuple[bytes, str]:
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=text,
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
            return bytes(audio_data), mime_type
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 30
                print(f"Límite por minuto alcanzado. Esperando {wait}s antes de reintentar...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"No se pudo sintetizar el turno después de 3 intentos: {text}")

    
    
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

    return bytes(audio_data), mime_type


def generate_audio_for_lesson(client: genai.Client, lesson: dict, mp3_path: Path):
    settings = lesson.get("audio_settings", {})
    speaking_rate = settings.get("speaking_rate", 0.85)
    base_style = settings.get(
        "style_prompt",
        "Pronunciación clara, pausas breves y ritmo pausado ideal para estudiantes.",
    )
    tone_a = settings.get("speaker_a_tone", "Cálido, paciente y claro")
    tone_b = settings.get("speaker_b_tone", "Amable, natural y pausado")

    combined_pcm = bytearray()
    last_mime = "audio/L16;rate=24000"
    # Pausa de 0.4 segundos en silencio entre cada turno (24kHz, 16-bit mono)
    pause_bytes = b"\x00\x00" * int(24000 * 0.4)

    for turn in lesson.get("dialogue", []):
        speaker = str(turn.get("speaker", "A")).upper()
        voice = VOICE_A if speaker == "A" else VOICE_B
        tone = tone_a if speaker == "A" else tone_b
        style = f"{base_style} {tone}"

        pcm, mime = synthesize_turn(client, turn["target"], voice, style)
        if pcm:
                combined_pcm.extend(pcm)
                combined_pcm.extend(pause_bytes)
                last_mime = mime
            time.sleep(30)

    temp_wav = mp3_path.with_suffix(".wav")
    temp_wav.write_bytes(pcm_to_wav(bytes(combined_pcm), last_mime))
    convert_to_mp3(temp_wav, mp3_path, speaking_rate=speaking_rate)
    temp_wav.unlink(missing_ok=True)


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
            "language": lesson.get("language", "et-EE"),
            "word_count": lesson.get("actual_word_count"),
            "lesson_url": f"Archives/Audio/{json_file.name}",
            "audio_url": f"Lessons/{mp3_file.name}" if mp3_file.exists() else None,
            "transcript_url": f"Archives/Transcriptions/{txt_file.name}" if txt_file.exists() else None,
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
        print(f"Generando audio para {json_file.name}...")
        lesson = json.loads(json_file.read_text(encoding="utf-8"))
        generate_audio_for_lesson(client, lesson, mp3_path)

    update_catalog()
    print("Catálogo actualizado.")


if __name__ == "__main__":
    main()
