🚀 Live Meeting Summarizer

Real-Time Speech-to-Text + Speaker Diarization + AI Summaries
A full end-to-end system that converts live meetings into speaker-labeled transcripts and structured summaries automatically in real time.

📌 Problem

Meetings are unstructured and difficult to review. Important points get missed, and manual note-taking is unreliable.

Existing tools:
1.Depend heavily on cloud APIs
2.Struggle with accurate speaker separation
3.Produce low-quality summaries

💡 Solution

This system provides a real-time meeting assistant that:
1.Converts speech to text
2.Identifies speakers
3.Generates structured summaries after the meeting ends

🎯 Core Features
1.Real-Time Speech-to-Text (Whisper / Vosk)
2.Speaker Diarization (Pyannote.audio + Hugging Face)
3.AI Summarization (LLaMA 3.1 / T5 / BART)
4.Streamlit UI with live transcription
5.Export to Markdown / PDF
6.Email delivery via SMTP
7.Local processing (offline support)
8.Evaluation metrics: WER, DER, ROUGE
9.Session logs stored in JSON / Parquet

🏗 System Architecture

Microphone Input
↓
Real-Time Audio Stream (PyAudio / SoundDevice)
↓
Speech-to-Text (Whisper / Vosk)
↓
Audio Storage
↓
Speaker Diarization (Pyannote.audio)
↓
Speaker-Labeled Transcript
↓
LLM Summarization (LLaMA / T5 / BART)
↓
Streamlit UI (Transcript + Summary)
↓
Export (PDF / Markdown) + Email

🧩 Tech Stack

1.Speech-to-Text: Whisper, Vosk
2.Audio Streaming: PyAudio, SoundDevice
3.Diarization: Pyannote.audio, Torchaudio
4.LLM Models: Groq (LLaMA 3.1), T5, BART
5.Frontend: Streamlit
6.Backend: Python (Threading, AsyncIO, Queue)
7.Evaluation: jiwer (WER), ROUGE, BLEU
8.Export: JSON, Markdown, PDF
9.Email: smtplib

🧱 Development Milestones
Milestone 1 — Real-Time STT
1.Threaded microphone capture
2.Whisper/Vosk integration
3.WER < 15%

Milestone 2 — Diarization + Summarization
1.Speaker diarization implemented
2.Transcript + speaker merging
3.LLM summarization pipeline
4.DER < 20%, ROUGE > 0.4

Milestone 3 — UI Integration
1.Full pipeline integration
2.Live transcription display
3.Async processing to prevent blocking
4.Export and email features

Milestone 4 — Optimization
1.Logging system
2.PDF/Markdown export
3.Fully documented
📊 Performance
1.WER < 15% (transcription accuracy)
2.DER < 20% (speaker separation)
3.ROUGE > 0.4 (summary quality)

🚀 Future Improvements
1.Multilingual support
2.Integration with Zoom / Google Meet / Teams
3.Action item extraction
4.Sentiment analysis
5.Vector search for past meetings
6.Docker + GPU deployment
7.Mobile version
📂 Project Structure
app/
├── main.py
├── components/
├── utils/
├── models/
data/
exports/
logs/
requirements.txt
README.md
⚙️ Setup
1.Clone the repository
2.git clone <repo-url>
3.cd live-meeting-summarizer
4.Install dependencies
5.pip install -r requirements.txt
6.Run the app
7.streamlit run app/main.py

📌 Conclusion
This system automates meeting transcription, speaker identification, and summarization in a single pipeline.
It reduces manual effort, improves clarity, and converts conversations into structured, actionable outputs.
