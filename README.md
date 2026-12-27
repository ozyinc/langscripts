# langscripts

Completely vibe-coded python scripts to ask Gemini to record listening exercises, listen to learner input, provide and summarize feedback. I use this for Dutch B1 Inburgering exercises and translating words.

### Install and run
```bash

# Install UV if not already
# curl -LsSf https://astral.sh/uv/install.sh | sh

# Create an API key for Gemini from Google AI studio: https://aistudio.google.com
echo GEMINI_API_KEY=<gemini API key> >> .env

uv run <script> <args>
```

### Summary of scripts:
* `word_translate.py`: Hands-off dictionary. This helps me while I am reading a book and don't know what some words. I keep it running and each time I don't know a word, I speak it out loud. 
* `transcribe_listen.py`: I use these to create transcripts of Dutch exercises, provided at [Inburgeren.nl](https://www.inburgeren.nl/examen-doen/oefenen.jsp). It can also be used to record other audio
* `speaking_practice.py`: For inburgering style questions, pass in some images and question text, then record your own audio to respond. Gives and stores feedback. The actual questions can be found on [Inburgeren.nl](https://www.inburgeren.nl/examen-doen/oefenen.jsp) but they have copyright, so can't share them here.
* `summarize_feedback.py`: After a lot of feedback stored by the previous script, generate a summary of yourself to take it with. 
* `recover_recording.py`: Helper by Claude to fix some broken recordings, this has happened during coding process
