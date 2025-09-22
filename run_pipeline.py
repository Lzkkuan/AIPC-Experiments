import os
from utils.preprocess import extract_audio, split_audio
from utils.transcribe import transcribe_chunk
from transformers import AutoProcessor  # Import AutoProcessor for model loading

def main():
    video_path = "data/videoplayback.mp4"
    temp_dir = "temp"
    audio_dir = os.path.join(temp_dir, "chunks")

    # Suppress the warning about symlinks (optional)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    
    # Load processor with custom code execution allowed
    MODEL_NAME = "MERaLiON/MERaLiON-2-10B-ASR"
    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print("🔄 Extracting audio...")
    audio_path = extract_audio(video_path, temp_dir)

    print("⏱️ Splitting into 30-second chunks...")
    chunk_paths = split_audio(audio_path, audio_dir)

    print("🧠 Transcribing each chunk...")
    full_transcript = ""
    for i, chunk in enumerate(chunk_paths):
        print(f"🔍 Transcribing chunk {i+1}/{len(chunk_paths)}...")
        text = transcribe_chunk(chunk)
        full_transcript += f"[Chunk {i+1}]\n{text}\n\n"

    print("\n✅ Transcription complete!\n")
    print(full_transcript)

if __name__ == "__main__":
    main()
