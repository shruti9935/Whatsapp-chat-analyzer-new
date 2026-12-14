"""Privacy mode: strip personal data before any chat text leaves the machine.

Everything the agents send to Gemini -- the question, earlier turns, and every
tool result -- passes through ``Redactor.redact`` first. Phone numbers and email
addresses become ``[phone]`` / ``[email]``. With name masking on, every
participant becomes ``Person 1``, ``Person 2``... in both the sender field and
the message text; the model reasons over the aliases, its tool calls are mapped
back to real names locally, and the final answer is un-masked only for display.
"""

import re

EMAIL_RE = re.compile(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+')

# A run of digits with the separators people put inside phone numbers. The digit
# count is checked separately (8-15), so a short "call at 5:30" or a date like
# 12/03/2024 (slashes are not a separator here) never matches.
PHONE_CANDIDATE_RE = re.compile(r'(?<![\w/])\+?\(?\d[\d \-().]{6,}\d(?![\w/])')

# "2024 2025" is two years, not a phone number; nor is a dashed or dotted date
# such as 2025-06-01 (every tool result carries one) or 01.06.2025.
YEARS_ONLY_RE = re.compile(r'^(?:(?:19|20)\d\d[ \-]*)+$')
DATE_LIKE_RE = re.compile(r'^(?:(?:19|20)\d\d-\d{1,2}-\d{1,2}'
                          r'|\d{1,2}[-.]\d{1,2}[-.](?:19|20)?\d\d)(?!\d)')

ALIAS_RE = re.compile(r'\bPerson (\d+)\b')


def _redact_phone(match):
    text = match.group(0)
    digits = re.sub(r'\D', '', text)
    stripped = text.strip()
    if (not 8 <= len(digits) <= 15 or YEARS_ONLY_RE.match(stripped)
            or DATE_LIKE_RE.match(stripped)):
        return text
    return '[phone]'


def redact_contacts(text):
    """Replace email addresses and phone numbers in one string."""
    text = EMAIL_RE.sub('[email]', text)
    return PHONE_CANDIDATE_RE.sub(_redact_phone, text)


class Redactor:
    """Holds the privacy settings and the participant alias table for one chat.

    ``enabled=False`` makes every method a no-op, so callers never branch.
    """

    def __init__(self, participants=(), enabled=True, mask_names=False):
        self.enabled = enabled
        self.mask_names = enabled and mask_names
        people = [p for p in participants if p and p != 'group_notification']
        self.alias = {p: 'Person %d' % i for i, p in enumerate(people, 1)}
        self.real = {a: p for p, a in self.alias.items()}

        # Longest first, so "Riya Sharma" is replaced before "Riya".
        patterns = {}
        for person, alias in self.alias.items():
            patterns[person] = alias
            first = person.split()[0] if person.split() else ''
            # A first name alone also identifies someone ("ask Riya"), but only
            # when it is a real word and no other participant shares it.
            if (len(first) >= 3 and first != person and not first.startswith('+')
                    and sum(1 for p in people if p.split()[0] == first) == 1):
                patterns.setdefault(first, alias)
        self._names = sorted(patterns.items(), key=lambda kv: -len(kv[0]))
        self._name_re = (re.compile(
            r'(?<!\w)(' + '|'.join(re.escape(n) for n, _ in self._names) + r')(?!\w)',
            re.IGNORECASE) if self._names else None)
        self._lookup = {n.lower(): a for n, a in self._names}

    # -- outgoing ---------------------------------------------------------------

    def redact(self, text):
        """What may be sent to the model."""
        if not self.enabled or not text:
            return text
        if self.mask_names and self._name_re is not None:
            # Names first: a participant saved as a phone number must become
            # "Person N", not an anonymous "[phone]".
            text = self._name_re.sub(lambda m: self._lookup[m.group(0).lower()], text)
        return redact_contacts(text)

    def user_label(self, user):
        """How one sender is shown to the model."""
        if self.mask_names:
            return self.alias.get(user, user)
        return user

    # -- incoming ---------------------------------------------------------------

    def resolve_user(self, value):
        """Map an alias the model used in a tool call back to the real sender."""
        if not value or not self.mask_names:
            return value
        return self.real.get(value.strip(), value)

    def unmask(self, text):
        """Put real names back into an answer, for local display only."""
        if not self.mask_names or not text:
            return text
        return ALIAS_RE.sub(
            lambda m: self.real.get(m.group(0), m.group(0)), text)
