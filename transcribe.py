import argparse
import librosa
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from utils import load_audio, preprocess_audio

def load_model():
    """
    Load the MERaLiON-2-10B-ASR model and processor.
    """
    repo_id = "MERaLiON/MERaLiON-2-10B-ASR"
    
    # Load processor and model
    processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo_id, 
        use_safetensors=True, 
        trust_remote_code=True
    )
    
    return processor, model

def transcribe_audio(audio_path, processor, model):
    """
    Transcribe audio using MERaLiON-2-10B-ASR.
    """
    # Load and preprocess audio
    audio_array, sample_rate = load_audio(audio_path)
    audio_array = preprocess_audio(audio_array)

    # Prepare the input for the model
    inputs = processor(audio=audio_array, return_tensors="pt", sampling_rate=16000)

    # Perform transcription
    generated_ids = model.generate(**inputs)
    transcription = processor.decode(generated_ids[0], skip_special_tokens=True)
    
    return transcription

def save_transcription(transcription, output_path):
    """
    Save the transcription to a text file.
    """
    with open(output_path, 'w') as f:
        f.write(transcription)

def main():
    """
    Main function to handle argument parsing and transcription.
    """
    parser = argparse.ArgumentParser(description="Transcribe Singlish audio to text using MERaLiON-2-10B-ASR.")
    parser.add_argument('--audio_file', type=str, required=True, help="Path to the input audio file (.m4a).")
    parser.add_argument('--output_file', type=str, default='audio_output/transcription.txt', help="Path to save the transcription.")
    
    args = parser.parse_args()

    # Load model and processor
    processor, model = load_model()

    # Transcribe audio
    transcription = transcribe_audio(args.audio_file, processor, model)

    # Save the transcription
    save_transcription(transcription, args.output_file)
    print(f"Transcription saved to {args.output_file}")

if __name__ == "__main__":
    main()
