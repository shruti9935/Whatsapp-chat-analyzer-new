import hashlib

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

import agents
import chatbot
import helper
import preprocessor
from privacy import Redactor
from tools import ChatTools

st.set_page_config(
    page_title="WhatsApp Chat Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Both panes scroll inside themselves, so the page itself never scrolls and the
# chat stays put while you read the dashboard. Heights are fixed pixels because
# st.container(height=...) takes no relative units.
DASH_HEIGHT = 700
CHAT_HEIGHT = 545

STYLE = """
<style>
  .block-container{padding-top:2.2rem;padding-bottom:1rem;max-width:1600px}
  header[data-testid="stHeader"]{height:0}
  /* the two panels */
  div[data-testid="stVerticalBlockBorderWrapper"]:has(div[data-testid="stVerticalBlock"]){
      border-radius:14px}
  .panel-title{font-size:1.05rem;font-weight:650;margin:0 0 .15rem}
  .panel-sub{font-size:.78rem;opacity:.65;margin:0 0 .6rem}
  .app-title{font-size:1.35rem;font-weight:680;margin:0;letter-spacing:-.01em}
  .app-sub{font-size:.8rem;opacity:.65;margin:.15rem 0 0}
  .hero{text-align:center;padding:4rem 0 1.5rem}
  .hero h1{font-size:2rem;margin:0 0 .5rem;letter-spacing:-.02em}
  .hero p{opacity:.7;margin:0}
  div[data-testid="stChatInput"] textarea{font-size:.9rem}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def show(fig):
    """Render a figure and release it.

    Streamlit reruns this script on every interaction; without the close, each
    rerun leaks a dozen matplotlib figures for the lifetime of the session.
    """
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# cached computation
#
# Every function here takes (chat_id, _text): Streamlit hashes a cache key from
# the arguments, and hashing the raw 10MB export cost ~23ms on each of the five
# lookups, on every rerun. The id is a digest computed once at upload; the
# leading underscore tells Streamlit to skip the text itself.
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Parsing chat...", max_entries=2)
def load_chat(chat_id, _text):
    # cache_resource, not cache_data: cache_data pickles what it stores and
    # unpickles it on every hit, which is 79ms of pure serialisation per call
    # for a 21MB frame. Nothing mutates this DataFrame -- helper only ever
    # slices it -- so handing back the same object is safe.
    return preprocessor.preprocessor(_text)


@st.cache_data(show_spinner="Crunching numbers...", max_entries=8)
def analyse(chat_id, _text, selected_user):
    """Every per-user aggregation, computed once per (chat, user).

    Caching only the parse was not enough: changing the dropdown re-ran the
    per-character emoji scan and URL extraction across the whole chat on every
    interaction.
    """
    df = load_chat(chat_id, _text)
    wordcloud = helper.create_wordcloud(selected_user, df)
    return {
        'stats': helper.fetch_stats(selected_user, df),
        'monthly': helper.monthly_timeline(selected_user, df),
        'daily': helper.daily_message(selected_user, df),
        'week': helper.week_activity_map(selected_user, df),
        'month': helper.month_activity_map(selected_user, df),
        'heatmap': helper.activity_heatmap(selected_user, df),
        # to_array(): the cache pickles what it stores, and the image is a
        # plain numpy array where a WordCloud object is not reliably picklable.
        'wordcloud': None if wordcloud is None else wordcloud.to_array(),
        'common': helper.most_common_words(selected_user, df),
        'emoji': helper.emoji_helper(selected_user, df),
    }


@st.cache_data(show_spinner=False, max_entries=2)
def busy_users(chat_id, _text):
    return helper.most_busy_users(load_chat(chat_id, _text))


@st.cache_resource(show_spinner="Indexing messages for search...", max_entries=2)
def chat_index(chat_id, _text):
    # Also cache_resource: the index holds ~600k posting entries and would be
    # pickled and unpickled on every rerun otherwise.
    return chatbot.build_index(load_chat(chat_id, _text))


@st.cache_resource(show_spinner="Embedding the chat for semantic search...",
                   max_entries=4)
def semantic_index(chat_id, _text, privacy_on, mask_names):
    """Chroma index of conversation windows, or None if embedding fails.

    Keyed on the privacy settings because the text is redacted before it is
    embedded -- switching privacy mode must not reuse an unredacted index.
    """
    from vector_store import VectorStore, gemini_embedder

    df = load_chat(chat_id, _text)
    redactor = Redactor(df['user'].unique(), privacy_on, mask_names)
    try:
        return VectorStore(gemini_embedder(chatbot.client())).build(
            df, redact=redactor.redact, label=redactor.user_label)
    except Exception:            # quota, network, model name: keep keyword search
        return None


# --------------------------------------------------------------------------- #
# upload
# --------------------------------------------------------------------------- #

def ingest(upload):
    # errors='replace' so one stray byte does not take down the whole upload.
    text = upload.getvalue().decode("utf-8", errors="replace")
    st.session_state.chat_text = text
    st.session_state.chat_id = hashlib.blake2b(
        text.encode('utf-8', 'replace'), digest_size=16).hexdigest()
    st.session_state.chat_name = upload.name
    # file_id is unique per upload, so re-uploading a *different* file that
    # happens to share a name is still recognised as a new chat.
    st.session_state.upload_id = upload.file_id
    st.session_state.chat_log = []
    # A question queued against the previous chat must not fire against this one.
    st.session_state.pop('pending', None)


if 'chat_text' not in st.session_state:
    left_pad, middle, right_pad = st.columns([1, 2, 1])
    with middle:
        st.markdown(
            "<div class='hero'><h1>💬 WhatsApp Chat Analyzer</h1>"
            "<p>Upload an exported chat to see the numbers — and to ask questions "
            "about it.</p></div>",
            unsafe_allow_html=True,
        )
        first = st.file_uploader("Chat export (.txt)", type=['txt'])
        if first is not None:
            ingest(first)
            st.rerun()
        st.caption(
            "In WhatsApp: open the chat → ⋮ → More → Export chat → Without media."
        )
    st.stop()

data = st.session_state.chat_text
chat_id = st.session_state.chat_id

try:
    df = load_chat(chat_id, data)
except ValueError as exc:
    st.error(str(exc))
    if st.button("Try another file"):
        del st.session_state['chat_text']
        st.rerun()
    st.stop()

# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #

head_title, head_user, head_file = st.columns([5, 2, 1.5], vertical_alignment="center")

with head_title:
    dated = df.dropna(subset=['date'])
    span = ("" if dated.empty else " · %s – %s" % (
        dated['date'].min().strftime('%d %b %Y'),
        dated['date'].max().strftime('%d %b %Y')))
    st.markdown(
        "<div class='app-title'>💬 %s</div><div class='app-sub'>%s messages%s</div>"
        % (st.session_state.chat_name.removesuffix('.txt'), f"{len(df):,}", span),
        unsafe_allow_html=True,
    )

# fetch unique users
user_list = df['user'].unique().tolist()
if 'group_notification' in user_list:
    user_list.remove('group_notification')
user_list.sort()
user_list.insert(0, "Overall")

with head_user:
    selected_user = st.selectbox("Analyse for", user_list, label_visibility="collapsed")

with head_file:
    with st.popover("↻ New file", width='stretch'):
        another = st.file_uploader("Chat export (.txt)", type=['txt'], key='reupload')
        # Compared by file_id, not name: a re-exported chat keeps its filename,
        # and comparing names meant uploading it again did nothing at all.
        if another is not None and another.file_id != st.session_state.upload_id:
            ingest(another)
            st.rerun()

# A partly-readable export used to go through silently, leaving the time-based
# charts mysteriously sparse. Say so instead.
unreadable = int(df['date'].isna().sum())
if unreadable:
    st.warning(
        "%d of %d timestamps could not be read, so those messages are missing "
        "from every time-based chart below. This usually means the export mixes "
        "date formats." % (unreadable, len(df))
    )

# Computed unconditionally: a button is True for exactly one rerun, so gating on
# one reset every headline number to 0 the moment the user touched the dropdown.
result = analyse(chat_id, data, selected_user)

dashboard, chat = st.columns([1.85, 1], gap="medium")

# --------------------------------------------------------------------------- #
# left pane — dashboard
# --------------------------------------------------------------------------- #

with dashboard:
    with st.container(height=DASH_HEIGHT, border=True):
        num_messages, words, num_media_messages, num_links = result['stats']

        stat_c1, stat_c2, stat_c3, stat_c4 = st.columns(4)
        stat_c1.metric("Messages", f"{num_messages:,}")
        stat_c2.metric("Words", f"{words:,}")
        stat_c3.metric("Media", f"{num_media_messages:,}")
        stat_c4.metric("Links", f"{num_links:,}")

        st.subheader("Monthly Timeline")
        timeline = result['monthly']
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(timeline['time'], timeline['message'], color='green')
        ax.tick_params(axis='x', labelrotation=90)
        show(fig)

        st.subheader("Daily Message")
        daily = result['daily']
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(daily['time'], daily['message'], color='green')
        ax.tick_params(axis='x', labelrotation=90)
        show(fig)

        st.subheader("Activity Map")
        map_c1, map_c2 = st.columns(2)

        with map_c1:
            st.caption("Most busy day")
            busy_day = result['week']
            fig, ax = plt.subplots()
            ax.bar(busy_day.index, busy_day.values)
            ax.tick_params(axis='x', labelrotation=90)
            show(fig)

        with map_c2:
            st.caption("Most busy month")
            busy_month = result['month']
            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values, color='red')
            ax.tick_params(axis='x', labelrotation=90)
            show(fig)

        st.subheader("Weekly Activity Map")
        user_heatmap = result['heatmap']
        if user_heatmap.empty:
            st.warning("Not enough data to display heatmap.")
        else:
            fig, ax = plt.subplots(figsize=(10, 3.6))
            sns.heatmap(user_heatmap, ax=ax)
            show(fig)

        if selected_user == "Overall":
            st.subheader("Most Busy Users")
            x, new_df = busy_users(chat_id, data)

            # Own columns: reusing map_c2 here put this table back up beside the
            # Activity Map, forty lines above its own heading.
            busy_c1, busy_c2 = st.columns([2, 1])

            with busy_c1:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(x.index, x.values, color='skyblue')
                ax.tick_params(axis='x', labelrotation=45)
                ax.set_ylabel("Number of Messages")
                ax.set_xlabel("User")
                show(fig)

            with busy_c2:
                st.dataframe(new_df, width='stretch')

        st.subheader("Wordcloud")
        df_wc = result['wordcloud']
        if df_wc is None:
            st.warning("Not enough text to build a wordcloud.")
        else:
            fig, ax = plt.subplots()
            ax.imshow(df_wc, interpolation='bilinear')
            ax.axis('off')
            show(fig)

        st.subheader("Most Common Words")
        most_common_df = result['common']
        if most_common_df.empty:
            st.warning("No words left to plot after filtering stop words and media.")
        else:
            fig, ax = plt.subplots(figsize=(10, 3.6))
            ax.bar(most_common_df['word'], most_common_df['count'])
            ax.tick_params(axis='x', labelrotation=90)
            show(fig)

        st.subheader("Emoji Analysis")
        emoji_df = result['emoji']
        if emoji_df.empty:
            st.warning("No emoji data available.")
        else:
            emoji_c1, emoji_c2 = st.columns(2)

            with emoji_c1:
                st.dataframe(emoji_df, width='stretch', height=260)

            with emoji_c2:
                fig, ax = plt.subplots()
                ax.pie(
                    emoji_df['count'].head(),
                    labels=emoji_df['emoji'].head(),
                    autopct='%0.2f%%'
                )
                show(fig)

# --------------------------------------------------------------------------- #
# right pane — chatbot
# --------------------------------------------------------------------------- #

# (button label, question sent). The label has to fit a third of a narrow
# column, so the full question lives in the tooltip.
SUGGESTIONS = [
    ("Themes", "What do we talk about most?"),
    ("Busiest month", "Summarise our busiest month and what was going on."),
    ("Tone", "How has the tone of our conversation changed over time?"),
]

def trace_label(trace):
    """'Stats agent, Search agent · 4 tool calls' for the collapsed trace."""
    used = []
    for event in trace:
        if event['kind'] == 'delegate' and event['tool'] not in used:
            used.append(event['tool'])
    calls = sum(1 for e in trace if e['kind'] == 'tool' and e['agent'] != 'Orchestrator')
    return "🧭 %s · %d tool call%s" % (', '.join(used) or 'Orchestrator only',
                                       calls, '' if calls == 1 else 's')


def render_trace(trace):
    """Which agent did what, in order."""
    for event in trace:
        if event['kind'] == 'delegate':
            st.markdown("**Orchestrator → %s**: %s" % (event['tool'], event['args']['task']))
        elif event['kind'] == 'tool' and event['agent'] != 'Orchestrator':
            args = ', '.join('%s=%r' % kv for kv in event['args'].items())
            st.markdown("&nbsp;&nbsp;🔧 `%s(%s)` → %s *(%d ms)*"
                        % (event['tool'], args, event['result'], event['ms']))
        elif event['kind'] == 'answer' and event['agent'] != 'Orchestrator':
            st.caption("%s answered" % event['agent'])


EMPTY_REPLY = ("_The model returned an empty answer — that usually means the question "
               "tripped a safety filter. Try rephrasing it._")

with chat:
    st.markdown(
        "<div class='panel-title'>💬 Ask your chat</div>"
        "<div class='panel-sub'>Multi-agent · %s messages</div>" % f"{len(df):,}",
        unsafe_allow_html=True,
    )

    opt_privacy, opt_names, opt_semantic = st.columns(3)
    privacy_on = opt_privacy.toggle(
        "Privacy mode", value=True,
        help="Replace phone numbers and emails with [phone] / [email] before "
             "anything is sent to Gemini.")
    mask_names = opt_names.toggle(
        "Mask names", value=False, disabled=not privacy_on,
        help="Show participants to the model as Person 1, Person 2... Names are "
             "put back in the answer on your screen only.") and privacy_on
    use_semantic = opt_semantic.toggle(
        "Semantic search", value=True,
        help="Embed up to 1,500 conversation windows with Gemini on the first "
             "question. Off: keyword search only, nothing embedded.")

    transcript = st.container(height=CHAT_HEIGHT - 45, border=True)
    log = st.session_state.setdefault('chat_log', [])
    has_key = bool(chatbot.api_key())

    if not has_key:
        transcript.info(
            "No `GEMINI_API_KEY` found. Add it to the `.env` file in the project "
            "folder and reload the page to enable the chatbot. The dashboard "
            "works without it."
        )
    elif not log:
        transcript.chat_message("assistant").markdown(
            "Ask anything about these %s messages. An orchestrator hands your "
            "question to Stats, Search and Summary agents, and the answer cites "
            "the messages it used." % f"{len(df):,}"
        )

    for turn in log:
        with transcript.chat_message(turn['role']):
            if turn.get('trace'):
                with st.expander(trace_label(turn['trace'])):
                    render_trace(turn['trace'])
            st.markdown(turn['content'])

    sugg_cols = st.columns(len(SUGGESTIONS))
    for col, (label, prompt) in zip(sugg_cols, SUGGESTIONS):
        if col.button(label, help=prompt, width='stretch', disabled=not has_key):
            st.session_state.pending = prompt
            st.rerun()

    # Disabled without a key: leaving it live only filled the transcript with
    # copies of the same "no API key" error.
    typed = st.chat_input("Ask about this chat…", disabled=not has_key)
    if typed:
        st.session_state.pending = typed
        st.rerun()

    question = st.session_state.pop('pending', None)
    if question and has_key:
        transcript.chat_message("user").markdown(question)

        # Built on demand, not at upload: the charts are what most people came
        # for. Both indexes are cached, so only the first question pays.
        index = chat_index(chat_id, data)
        store = (semantic_index(chat_id, data, privacy_on, mask_names)
                 if use_semantic else None)
        redactor = Redactor(df['user'].unique(), privacy_on, mask_names)
        team = agents.ChatAgents(
            ChatTools(df, index=index, vector_store=store,
                      user_label=redactor.user_label),
            agents.GeminiLLM(chatbot.client()),
            redactor,
        )

        with transcript.chat_message("assistant"):
            failed, trace = False, []
            with st.status("Agents working...", expanded=False) as status:
                try:
                    reply, trace = team.ask(
                        question,
                        # Failed turns are not answers; replaying them to the
                        # model as its own words only teaches it to repeat them.
                        [t for t in log if not t.get('error')],
                    )
                    status.update(label=trace_label(trace), state="complete")
                except Exception as exc:        # network, auth, quota, SDK
                    failed, reply = True, "⚠️ " + chatbot.friendly_error(exc)
                    status.update(label="Failed", state="error")
                render_trace(trace)

            if not str(reply).strip() or reply == '(no answer)':
                failed, reply = True, EMPTY_REPLY
            st.markdown(reply)

        # The question is tagged too, so a failed exchange drops as a pair --
        # filtering only the reply left the model a question nobody answered.
        log.append({'role': 'user', 'content': question, 'error': failed})
        log.append({'role': 'assistant', 'content': reply, 'error': failed,
                    'trace': trace})
