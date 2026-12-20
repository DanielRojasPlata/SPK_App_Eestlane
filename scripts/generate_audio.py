import base64
import json
import os
import subprocess
import wave
from pathlib import Path
from google import genai
from google.genai import types

LESSONS_DIR = Path("Archives/Audio")          # Aquí se guardan los .json
AUDIO_DIR = Path("Lessons")          # Aquí se guardarán los .mp3 nuevos
TRANSCRIPTS_DIR = Path("Archives/Transcriptions")  # Aquí se guardan los .txt
CATALOG_PATH = Path("catalog.json")

MODEL_NAME = "gemini-3.8-flash-tts"
VOICE_A = "Kore"   # Voz del Hablante A
VOICE_B = "Puck"   # Voz del Hablante B


def save_pcm_as_wav(pcm_bytes: bytes, wav_path: Path, sample_rate: int = 24000):
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def convert_to_mp3(input_wav: Path, output_mp3: Path, speaking_rate: float):
    rate = max(0.5, min(1.5, float(speaking_rate)))
    cmd = [
        "ffmpeg", "-y", "-i", str(input_wav),
        "-filter:a", f"atempo={rate}",
        "-codec:a", "libmp3lame", "-qscale:a", "4",
        str(output_mp3),
    ]
    subprocess.run(cmd, check=True)


def generate_audio_for_lesson(client: genai.Client, lesson: dict, mp3_path: Path):
    settings = lesson.get("audio_settings", {})
    speaking_rate = settings.get("speaking_rate", 0.85)
    style_prompt = settings.get(
        "style_prompt",
        "Hablen con pronunciación clara, pausas breves y ritmo pausado ideal para estudiantes.",
    )
    tone_a = settings.get("speaker_a_tone", "Cálido, paciente y claro")
    tone_b = settings.get("speaker_b_tone", "Amable, natural y pausado")

    lines = [
        f"Speaker {turn['speaker']}: {turn['target']}"
        for turn in lesson.get("dialogue", [])
    ]
    prompt = (
        f"{style_prompt}\n"
        f"Speaker A tone: {tone_a}.\n"
        f"Speaker B tone: {tone_b}.\n"
        f"Read the following {lesson.get('language', 'et-EE')} dialogue aloud:\n\n"
        + "\n".join(lines)
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=[
                        types.SpeakerVoiceConfig(
                            speaker="Speaker A",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=VOICE_A
                                )
                            ),
                        ),
                        types.SpeakerVoiceConfig(
                            speaker="Speaker B",
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=VOICE_B
                                )
                            ),
                        ),
                    ]
                )
            ),
        ),
    )

    inline_data = response.candidates[0].content.parts[0].inline_data
    audio_bytes = inline_data.data
    if isinstance(audio_bytes, str):
        audio_bytes = base64.b64decode(audio_bytes)

    temp_wav = mp3_path.with_suffix(".wav")
    if audio_bytes[:4] == b"RIFF":
        temp_wav.write_bytes(audio_bytes)
    else:
        save_pcm_as_wav(audio_bytes, temp_wav)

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
    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(
    api_key=api_key,
    http_options={"api_version": "v1beta"},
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
