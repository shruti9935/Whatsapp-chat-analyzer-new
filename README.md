# WhatsApp Chat Analyzer

A Streamlit app that turns a WhatsApp chat export into a split screen: a
statistics dashboard on the left, and a chatbot you can ask about the same
conversation on the right.

The dashboard covers message/word/media/link totals, monthly and daily
timelines, busiest day, month and hour-of-week heatmap, most active users, a
wordcloud, the most common words, and emoji usage.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (http://localhost:8501 by default) and upload
your export in the sidebar.

## Getting a chat export

In WhatsApp, open the chat → **⋮ / chat name → More → Export chat → Without
media**. That produces a `.txt` file — upload that.

Both 12-hour (`12/03/2024, 9:15 pm -`) and 24-hour (`12/03/24, 21:15 -`)
exports are supported, with 2- or 4-digit years. If the file is not a WhatsApp
export, or its timestamps cannot be read, the app says so instead of showing
empty charts.

## Layout

| File | Role |
| --- | --- |
| `app.py` | Streamlit UI: dashboard on the left, chat panel on the right |
| `preprocessor.py` | Parses the raw export into a DataFrame |
| `helper.py` | Per-user aggregations behind each chart |
| `chatbot.py` | Message search, the facts block, and the Gemini call |
| `stop_hinglish.txt` | Hindi + English stop words filtered from word stats |

## Chatbot

The right-hand panel answers questions about the chat you uploaded. It needs a
[Gemini API key](https://aistudio.google.com/apikey). Put it in a `.env` file in
this folder:

```
GEMINI_API_KEY=your-key-here
```

or set it as an environment variable. Without a key the dashboard still works
and the chat input is disabled.

Every answer is grounded in two things: a block of statistics computed from the
whole export, and messages retrieved for the question. Questions naming a period
("what did we talk about in July 2026?") are answered from that period rather
than from messages that happen to contain the word "july". If a word of the
question appears nowhere in the chat, the answer says so instead of guessing.

Optional: set `GEMINI_MODEL` to use a model other than the default.

## Privacy

A chat export is a private conversation. `.gitignore` keeps exports, `.vcf`
contact cards and `.env` out of the repository — keep it that way if you fork
this. Uploaded chats are held in the Streamlit session only; the excerpts sent
to answer a question go to the Gemini API.
