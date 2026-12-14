# WhatsApp Chat Analyzer

A Streamlit app that turns a WhatsApp chat export into a split screen: a
statistics dashboard on the left, and a **multi-agent assistant** on the right
that answers questions about the same conversation with tool calls and cited
messages. The same tools are also exposed as an **MCP server**, so Claude
Desktop, Cursor or any MCP client can query a chat export directly.

The dashboard covers message/word/media/link totals, monthly and daily
timelines, busiest day, month and hour-of-week heatmap, most active users, a
wordcloud, the most common words, and emoji usage.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (http://localhost:8501 by default) and upload
your export.

The assistant needs a [Gemini API key](https://aistudio.google.com/apikey). Put
it in a `.env` file in this folder, or set it as an environment variable:

```
GEMINI_API_KEY=your-key-here
```

Without a key the dashboard still works and the chat input is disabled.
Optional: `GEMINI_MODEL` picks a model other than the default
(`gemini-3.7-flash`).

## Getting a chat export

In WhatsApp, open the chat → **⋮ / chat name → More → Export chat → Without
media**. That produces a `.txt` file — upload that.

Both 12-hour (`12/03/2024, 9:15 pm -`) and 24-hour (`12/03/24, 21:15 -`)
exports are supported, with 2- or 4-digit years and day-first or month-first
dates. If the file is not a WhatsApp export, or its timestamps cannot be read,
the app says so instead of showing empty charts.

## The multi-agent assistant

```
                         question (+ recent turns)
                                   │
                          ┌────────▼────────┐
                          │  Privacy layer  │  phones/emails → [phone]/[email]
                          │  (privacy.py)   │  optional names → Person 1, 2…
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  Orchestrator   │  plans, delegates, writes the
                          │                 │  final cited answer
                          └──┬──────┬─────┬─┘
             ask_stats_agent │      │     │ ask_summary_agent
                             │      │ ask_search_agent
                ┌────────────▼┐ ┌───▼──────────┐ ┌▼─────────────┐
                │ Stats agent │ │ Search agent │ │Summary agent │
                └──────┬──────┘ └──────┬───────┘ └──────┬───────┘
                       │  Gemini function calling       │
                ┌──────▼────────────────▼────────────────▼──────┐
                │              tools.py  (ChatTools)             │
                │  helper.py stats · keyword index · ChromaDB    │
                └────────────────────────────────────────────────┘
                                   │
                         parsed chat (pandas)
```

Each agent is its own Gemini function-calling loop (at most 6 tool rounds, then
it must answer). The orchestrator never sees raw tool output, only the
specialists' short answers, which keeps its context small. It can call several
specialists in one turn when a question needs more than one kind of answer.

| Agent | Answers | Tools |
| --- | --- | --- |
| Orchestrator | Plans the question, delegates, combines the answers | `ask_stats_agent`, `ask_search_agent`, `ask_summary_agent` |
| Stats agent | Counts, rankings, activity over time, top words and emoji | `chat_overview`, `user_stats`, `most_active_users`, `activity_timeline`, `top_words`, `top_emojis` |
| Search agent | When something was said, who said it, quotes in context | `semantic_search`, `keyword_search`, `get_context`, `chat_overview` |
| Summary agent | What a period or person's messages were about, themes, tone | `get_messages`, `activity_timeline`, `keyword_search`, `chat_overview` |

| Tool | What it returns |
| --- | --- |
| `chat_overview` | Participants, date range, totals |
| `user_stats` | Messages, words, media, links per participant, for any date range |
| `most_active_users` | Ranking with share of messages |
| `activity_timeline` | Counts by month, day, weekday or hour, plus the busiest bucket |
| `top_words` / `top_emojis` | Most used words (stop words removed) / emoji |
| `keyword_search` | Messages matching a query, inflections included, filterable by person and dates |
| `semantic_search` | Conversation passages by meaning (Gemini embeddings in ChromaDB) |
| `get_messages` | An even sample of messages across a period, for summaries |
| `get_context` | The messages around one message id |

All filters take `user`, `start` and `end` (`YYYY`, `YYYY-MM` or
`YYYY-MM-DD`). Every message in a tool result carries an `id`, date and sender,
and agents cite what they quote as `[#id, date, sender]`.

**Agent trace.** Each answer in the chat panel has a collapsible trace showing
which agents ran, each tool call with its arguments, a one-line result and its
time in milliseconds.

**Semantic search.** On the first question the chat is cut into windows of 8
consecutive messages and up to 1,500 windows (spread evenly over the whole
chat) are embedded with `gemini-embedding-001` (768 dimensions) into an
in-memory ChromaDB collection with cosine HNSW. Turn the **Semantic search**
toggle off to skip embedding; `semantic_search` then falls back to keyword
search, as it also does if embedding fails.

## Privacy mode

A chat export is a private conversation, and answering a question sends parts
of it to the Gemini API. The chat panel has two toggles:

- **Privacy mode** (on by default): phone numbers and email addresses are
  replaced with `[phone]` and `[email]` in everything sent to the model: the
  question, earlier turns, the chat overview, every tool result, and the text
  embedded for semantic search. Dates, times and years are left alone.
- **Mask names**: participants become `Person 1`, `Person 2`… in senders and
  in message text (full names, and first names when no one else shares them).
  When the model calls a tool with `user="Person 2"`, the alias is mapped back
  to the real name locally, and the final answer shows the real names again on
  your screen only.

`.gitignore` keeps exports, `.vcf` contact cards and `.env` out of the
repository — keep it that way if you fork this. Uploaded chats are held in the
Streamlit session only.

## MCP server

`mcp_server.py` exposes the same tools (plus `load_chat`) over stdio with the
official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk).

```bash
python mcp_server.py            # stdio; a client normally starts it for you
```

**Claude Desktop**: add this to `claude_desktop_config.json` (Settings →
Developer → Edit Config), with your own paths:

```json
{
  "mcpServers": {
    "whatsapp-chat": {
      "command": "C:/path/to/Whatsapp-chat-analyzer-new/.venv/Scripts/python.exe",
      "args": ["C:/path/to/Whatsapp-chat-analyzer-new/mcp_server.py"],
      "env": {
        "WHATSAPP_CHAT_PATH": "C:/path/to/WhatsApp Chat with Friends.txt",
        "WHATSAPP_MASK_NAMES": "off"
      }
    }
  }
}
```

**Cursor**: the same block goes in `.cursor/mcp.json` (project) or
`~/.cursor/mcp.json` (global). On macOS/Linux the interpreter is
`.venv/bin/python`.

Then ask, for example, "Load my chat and tell me who replies most at night."
Without `WHATSAPP_CHAT_PATH`, the client calls `load_chat` with a path first.

| Variable | Default | Effect |
| --- | --- | --- |
| `WHATSAPP_CHAT_PATH` | – | Export to load at start |
| `WHATSAPP_PRIVACY` | `on` | Redact phones and emails in results |
| `WHATSAPP_MASK_NAMES` | `off` | Show participants as `Person N` |
| `WHATSAPP_SEMANTIC` | `on` | Build the embedding index when `GEMINI_API_KEY` is set |

## Layout

| File | Role |
| --- | --- |
| `app.py` | Streamlit UI: dashboard on the left, agent chat with trace on the right |
| `agents.py` | Orchestrator and specialist agents, Gemini function-calling loop |
| `tools.py` | The tool implementations and their schemas (`TOOL_SPECS`) |
| `vector_store.py` | Conversation-window embeddings in ChromaDB |
| `privacy.py` | Phone/email redaction and name aliasing |
| `mcp_server.py` | The tools as an MCP server |
| `chatbot.py` | Keyword index with inflections and date scoping, Gemini client |
| `preprocessor.py` | Parses the raw export into a DataFrame |
| `helper.py` | Per-user aggregations behind each chart |
| `stop_hinglish.txt` | Hindi + English stop words filtered from word stats |

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

57 tests run offline against a small synthetic chat
(`tests/fixtures/sample_chat.txt`, made-up names and numbers). The model is
replaced by a scripted fake, so no API key is needed. They cover the parser,
every tool, ChromaDB search with a stub embedder, routing to each agent
(including two agents in one turn and the step budget), what reaches the model
with privacy on and off, the Gemini request/response conversion, MCP tool
registration and privacy settings, and the full Streamlit app through
`streamlit.testing.AppTest`, plus readable messages for API failures.

### Checked against the real API (15 Dec 2026)

Run with a real `GEMINI_API_KEY` whose Google project had no billing set up, so
Gemini refused every call (`403 PERMISSION_DENIED`, free tier not available).
That made it a real-world failure test rather than an answer-quality test:

| What | Result |
|---|---|
| MCP server over stdio with a real MCP client | 11 tools listed; `load_chat`, `most_active_users`, `keyword_search`, `semantic_search`, `get_context` all returned data; the phone number came back as `[phone]` |
| Semantic index when embedding is refused | falls back to keyword search; `load_chat` now says why in `semantic_search_note` |
| Streamlit app in Chrome | chat uploads, charts render, a question in the chat panel shows a one-line "turn on billing" message instead of the raw API error |

A second run the same day, on a free-tier key with `GEMINI_MODEL=gemini-3.1-flash-lite`
(the default `gemini-3.7-flash` had used its free daily quota), checked the agents
on `tests/fixtures/sample_chat.txt` with privacy on:

| Question | Route | Result |
|---|---|---|
| Who sent the most messages in June 2025? | Orchestrator → Stats agent → `most_active_users` | Asha Verma, 3 of 7 messages (correct), 14.1 s |
| When did we plan the Goa trip and who said what about tickets? | → Search agent → `semantic_search` | 1 June 2025, flight price and booking deadline, cited `[#1]`, `[#2]`, `[#4]`, 11.5 s |
| Summarise what happened in July 2025. | → Summary agent → `chat_overview`, `get_messages` | exam results and hotel deposit, cited `[#8]`, `[#10]`, `[#12]`, 18.6 s |
| How many messages did Ben send, and what did he say about exam results? | → Stats agent **and** Search agent | 5 messages, quoted message 8, 11.8 s |

Every cited message id existed in the chat, and neither the test phone number nor
the test email appeared in any request sent to Gemini (20 generate calls, 2 embed
calls). Still to check: Claude Desktop / Cursor connecting to the MCP server.
