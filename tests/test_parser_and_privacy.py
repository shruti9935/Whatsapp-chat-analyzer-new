import pytest

import preprocessor
from privacy import Redactor, redact_contacts


# -- parser -----------------------------------------------------------------------

def test_parses_every_message(df):
    assert len(df) == 17
    assert set(df['user']) == {'Asha Verma', 'Ben', 'Chetan', 'group_notification'}
    assert df['date'].notna().all()


def test_multiline_message_stays_together(df):
    message = df.loc[8, 'message']
    assert message.startswith('Exam results are out')
    assert 'at the usual cafe' in message


def test_system_lines_are_notifications(df):
    assert df.loc[0, 'user'] == 'group_notification'
    assert df.loc[16, 'message'] == 'Chetan left'


def test_rejects_non_whatsapp_text():
    with pytest.raises(ValueError):
        preprocessor.preprocessor('just some notes\nnothing here')


# -- privacy ----------------------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    ('call +91 90000 12345 now', 'call [phone] now'),
    ('my no. is 9876543210', 'my no. is [phone]'),
    ('(555) 123-4567 office', '[phone] office'),
    ('mail me at a.b+c@example.co.in', 'mail me at [email]'),
])
def test_contacts_are_redacted(text, expected):
    assert redact_contacts(text) == expected


@pytest.mark.parametrize('text', [
    'meet at 5:30 on 12/03/2024',
    'plans for 2025 2026 were amazing',
    'around 6k per person, 1200 each',
    'sent on 2025-06-01 09:05',
    'due 01-06-2025 or 01.06.25',
])
def test_ordinary_numbers_survive(text):
    assert redact_contacts(text) == text


def test_disabled_redactor_changes_nothing():
    r = Redactor(['Asha Verma'], enabled=False, mask_names=True)
    assert r.redact('Asha Verma +91 90000 12345') == 'Asha Verma +91 90000 12345'
    assert r.user_label('Asha Verma') == 'Asha Verma'


def test_name_masking_round_trip():
    r = Redactor(['Asha Verma', 'Ben', 'group_notification'], mask_names=True)
    assert r.user_label('Asha Verma') == 'Person 1'
    # full name, then first name alone, case-insensitively
    assert r.redact('Asha Verma said asha, ask Ben') == 'Person 1 said Person 1, ask Person 2'
    assert r.resolve_user('Person 2') == 'Ben'
    assert r.unmask('Person 1 sent 3 messages') == 'Asha Verma sent 3 messages'


def test_names_kept_without_masking():
    r = Redactor(['Asha Verma'], mask_names=False)
    assert r.redact('Asha Verma: 9876543210') == 'Asha Verma: [phone]'
    assert r.unmask('Person 1') == 'Person 1'


def test_participant_saved_as_number_gets_alias():
    r = Redactor(['+91 90000 11111', 'Ben'], mask_names=True)
    assert r.redact('+91 90000 11111 joined') == 'Person 1 joined'


def test_shared_first_names_are_not_masked_alone():
    r = Redactor(['Riya Shah', 'Riya Kapoor'], mask_names=True)
    # "Riya" alone could be either person, so it is left as is
    assert r.redact('Riya Shah and Riya') == 'Person 1 and Riya'
