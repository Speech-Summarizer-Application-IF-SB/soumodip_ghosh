# 🎙️ Live Meeting Summarizer

## 🚀 AI-Powered Real-Time Meeting Intelligence Platform

Transform live conversations into structured knowledge using Speech-to-Text, Speaker Identification, and Large Language Models.

---

## 🌐 Live Demo

**Deployed Application:**

Add your deployed URL here:

```text
https://your-deployed-app-url.com
```

---

# 📖 Overview

Live Meeting Summarizer is an AI-powered platform that automatically converts spoken conversations into structured, searchable, and actionable meeting summaries.

The system captures live audio, transcribes speech into text, identifies individual speakers, and generates concise AI-generated summaries without requiring manual note-taking.

This solution combines modern Speech Recognition, Speaker Diarization, and Large Language Models (LLMs) into a unified workflow.

---

# ❗ Problem Statement

Organizations conduct thousands of meetings every day.

However, meeting information is often lost because:

* Team members forget important discussions.
* Manual note-taking is slow and error-prone.
* Long recordings are difficult to review.
* Important decisions become difficult to track.
* Existing solutions often require expensive cloud subscriptions.

As a result, productivity decreases and valuable knowledge gets lost.

---

# 🌍 Real-World Impact

Poor meeting documentation can result in:

* Missed action items
* Reduced accountability
* Knowledge loss
* Communication gaps
* Increased project delays

For businesses, educational institutions, healthcare organizations, and research teams, meeting intelligence has become a critical requirement.

This project addresses these challenges through automated AI-driven summarization.

---

# 💡 Proposed Solution

The Live Meeting Summarizer provides an end-to-end AI pipeline that:

1. Captures live audio streams.
2. Converts speech into text.
3. Identifies individual speakers.
4. Creates speaker-labeled transcripts.
5. Generates concise meeting summaries.
6. Exports reports in multiple formats.
7. Enables easy sharing through email.

The entire workflow significantly reduces manual effort while improving meeting documentation quality.

---

# 🏗️ System Architecture

```text
Microphone Input
        │
        ▼
Audio Capture Layer
(PyAudio / SoundDevice)
        │
        ▼
Speech-to-Text Engine
(Whisper / Vosk)
        │
        ▼
Raw Transcript
        │
        ▼
Speaker Diarization
(Pyannote.audio)
        │
        ▼
Speaker-Labeled Transcript
        │
        ▼
AI Summarization Layer
(LLaMA 3.1 / BART / T5)
        │
        ▼
Structured Summary
        │
        ▼
Streamlit Dashboard
        │
        ├── PDF Export
        ├── Markdown Export
        └── Email Sharing
```

---

# ⚙️ How the System Works

## Step 1: Audio Collection

The application captures live audio from a microphone or uploaded recording.

---

## Step 2: Speech Recognition

Whisper or Vosk converts spoken language into machine-readable text.

Output:

```text
Speaker: Unknown

"Today's meeting will discuss project milestones..."
```

---

## Step 3: Speaker Diarization

Pyannote.audio separates speakers and labels speech segments.

Example:

```text
Speaker 1:
Let's start today's meeting.

Speaker 2:
Sure, let's discuss the progress.
```

---

## Step 4: Transcript Processing

The transcript is cleaned and merged into a structured format suitable for LLM processing.

---

## Step 5: AI Summarization

The processed transcript is passed to Large Language Models such as:

* LLaMA 3.1
* BART
* T5

The model generates:

* Meeting Overview
* Key Decisions
* Action Items
* Important Discussions
* Next Steps

---

## Step 6: Export & Sharing

Users can:

* Download summaries
* Export PDFs
* Export Markdown reports
* Send summaries via Email

---

# 🧰 Technology Stack

## Speech Recognition

* OpenAI Whisper
* Vosk

## Speaker Identification

* Pyannote.audio
* Torchaudio

## Large Language Models

* LLaMA 3.1
* BART
* T5

## Frontend

* Streamlit

## Backend

* Python
* AsyncIO
* Threading
* Queue Management

## Evaluation

* WER
* DER
* ROUGE
* BLEU

## Storage

* JSON
* Parquet

---

# ✨ Key Features

### Real-Time Transcription

Live speech-to-text conversion.

### Speaker Recognition

Automatic speaker separation.

### AI Summaries

LLM-generated structured summaries.

### Offline Capability

Local execution support.

### Export Options

PDF, Markdown, JSON.

### Email Integration

Automatic summary delivery.

### Evaluation Dashboard

Performance monitoring through standard NLP metrics.

---

# 📂 Project Structure

```text
Speech-Summarizer-Application/

├── Milestone_1/
├── Milestone_2/
├── Milestone_3/
├── Milestone_4/
│
├── uploads/
├── output_files/
├── web_app_ss/
│
├── README.md
├── requirements.txt
├── LICENSE
│
└── app/
    ├── main.py
    ├── models/
    ├── utils/
    └── components/
```

---

# 🔧 Installation Guide

## Clone Repository

```bash
git clone https://github.com/soumodip615c/Speech-Summarizer-Application-IF-SB.git
```

```bash
cd Speech-Summarizer-Application-IF-SB
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

## Start Streamlit

```bash
streamlit run app/main.py
```

Default URL:

```text
http://localhost:8501
```

---

# 📊 Evaluation Metrics

## Word Error Rate (WER)

Measures transcription accuracy.

Target:

```text
WER < 15%
```

---

## Diarization Error Rate (DER)

Measures speaker identification accuracy.

Target:

```text
DER < 20%
```

---

## ROUGE Score

Measures summary quality.

Target:

```text
ROUGE > 0.40
```

---

# 📈 Results

The system successfully:

✅ Converts live speech into text

✅ Identifies multiple speakers

✅ Generates structured summaries

✅ Exports reports automatically

✅ Reduces manual note-taking effort

✅ Improves meeting documentation efficiency

---

# 📸 Application Screenshots

Add screenshots here:

```markdown
![Dashboard](images/dashboard.png)

![Live Transcription](images/transcription.png)

![Generated Summary](images/summary.png)
```

#

---

# 👨‍💻 Author

**Soumodip Ghosh**

B.Tech CSE (Data Science)

MCKV Institute of Engineering

GitHub:
https://github.com/soumodip615c

LinkedIn:
(Add LinkedIn URL)

---

# 📜 License

This project is licensed under the MIT License.

---

# 🎯 Conclusion

Live Meeting Summarizer demonstrates how Speech Recognition, Speaker Diarization, and Large Language Models can be combined to create an intelligent meeting assistant.

The system transforms raw conversations into structured, searchable, and actionable insights, reducing manual effort while improving productivity, collaboration, and organizational knowledge retention.
