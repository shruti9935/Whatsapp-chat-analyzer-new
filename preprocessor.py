import re

import pandas as pd

# WhatsApp prefixes every message with a timestamp at the start of a line:
#   12/03/2024, 9:15 pm -      12/03/24, 21:15 -      12/03/24, 9:15:30 pm -
# Anchored with ^/MULTILINE so a timestamp-looking string inside a message body
# cannot split it, and [ \t] (not \s) around the dash so the separator can never
# swallow the newline that ends the line.
TIMESTAMP_RE = re.compile(
    # \s* lives *inside* the optional am/pm group: outside it, a 24-hour stamp
    # captures a trailing space and no strptime format then matches it.
    r'^(\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?)[ \t]*-[ \t]*',
    re.IGNORECASE | re.MULTILINE,
)

# The sender is everything up to the first ": ".
USER_RE = re.compile(r'([\w\W]+?):\s')

# Exports differ by phone locale: 2- or 4-digit years, 12- or 24-hour clocks,
# with or without seconds, day-first or month-first. The old code hardcoded one
# of these and coerced everything else to NaT.
#
# Order matters. _parse_dates returns the first format that reads the *whole*
# column, so every day-first pattern is tried before any month-first one: a
# chat whose days all happen to be <= 12 is genuinely ambiguous, and day-first
# is WhatsApp's default outside the US.
DATE_FORMATS = (
    '%d/%m/%Y, %I:%M %p',
    '%d/%m/%y, %I:%M %p',
    '%d/%m/%Y, %H:%M',
    '%d/%m/%y, %H:%M',
    '%d/%m/%Y, %I:%M:%S %p',
    '%d/%m/%y, %I:%M:%S %p',
    '%d/%m/%Y, %H:%M:%S',
    '%d/%m/%y, %H:%M:%S',
    # US-locale exports. Without these, 10/1/23 silently parsed as 10 January
    # and 10/13/23 became NaT -- wrong dates and half-empty charts, no error.
    '%m/%d/%Y, %I:%M %p',
    '%m/%d/%y, %I:%M %p',
    '%m/%d/%Y, %H:%M',
    '%m/%d/%y, %H:%M',
    '%m/%d/%Y, %I:%M:%S %p',
    '%m/%d/%y, %I:%M:%S %p',
    '%m/%d/%Y, %H:%M:%S',
    '%m/%d/%y, %H:%M:%S',
)


def _normalise(data):
    """Fold the export down to one predictable shape before anything parses it."""
    data = (data.lstrip('\ufeff')
                .replace('\r\n', '\n')
                .replace('\r', '\n')
                .replace('\u202f', ' ')   # narrow no-break space before am/pm
                .replace('\u00a0', ' '))
    # "9:15 p.m." -> "9:15 pm", which strptime can actually read.
    return re.sub(r'\b([ap])\.\s?m\.', r'\1m', data, flags=re.IGNORECASE)


def _parse_dates(stamps):
    """Pick whichever known format reads the most timestamps in this export."""
    series = pd.Series(stamps, dtype='object')

    best, best_hits = None, 0
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(series, format=fmt, errors='coerce')
        hits = int(parsed.notna().sum())
        if hits == len(series):
            return parsed
        if hits > best_hits:
            best, best_hits = parsed, hits

    if best_hits:
        # A partial win leaves NaT rows behind; app.py counts them and warns,
        # because the alternative is a silently half-empty timeline.
        return best
    return pd.to_datetime(series, dayfirst=True, errors='coerce')


def _periods(hours):
    """Zero-padded hour buckets, so lexicographic order is chronological order.

    The heatmap sorts its columns as strings; '9-10' would land between '23-00'
    and '0-1'. '09-10' does not.
    """
    return hours.map(
        lambda h: pd.NA if pd.isna(h) else '%02d-%02d' % (int(h), (int(h) + 1) % 24)
    )


def preprocessor(data):
    data = _normalise(data)

    # re.split with one capture group -> [preamble, stamp, body, stamp, body, ...].
    # Splitting the whole transcript (rather than matching line by line) keeps the
    # continuation lines of multi-line messages attached to their message.
    parts = TIMESTAMP_RE.split(data)
    stamps = [stamp.strip() for stamp in parts[1::2]]
    bodies = [body.rstrip('\n') for body in parts[2::2]]

    if not stamps:
        raise ValueError(
            "No WhatsApp messages found in this file. Use 'Export chat' in "
            "WhatsApp and upload the .txt file it produces."
        )

    dates = _parse_dates(stamps)
    if not dates.notna().any():
        raise ValueError(
            "Found %d messages but could not read any of their timestamps "
            "(the first one looks like %r)." % (len(stamps), stamps[0])
        )

    users, messages = [], []
    for body in bodies:
        # maxsplit=1: without it a message containing a second ': ' is split
        # again and entry[2] ends up empty, silently blanking the message.
        entry = USER_RE.split(body, maxsplit=1)
        if len(entry) > 1 and '\n' not in entry[1]:
            users.append(entry[1])
            messages.append(entry[2])
        else:
            users.append('group_notification')
            messages.append(body)

    df = pd.DataFrame({'date': dates, 'user': users, 'message': messages})

    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute
    df['period'] = _periods(df['hour'])

    return df
