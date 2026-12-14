"""API failures are shown as one readable line, not the SDK's JSON dump."""
import chatbot


class FakeAPIError(Exception):
    def __init__(self, code, message):
        super().__init__('%s %s' % (code, message))
        self.code = code


def test_no_billing_project():
    exc = FakeAPIError(403, "PERMISSION_DENIED. {'message': 'The Gemini API free tier is "
                            "not available for this project. ... billing'}")
    msg = chatbot.friendly_error(exc)
    assert 'billing' in msg and 'charts above still work' in msg
    assert '{' not in msg


def test_bad_key_rate_limit_missing_model_and_outage():
    assert 'rejected the API key' in chatbot.friendly_error(FakeAPIError(400, 'API_KEY_INVALID'))
    assert 'rate limit' in chatbot.friendly_error(FakeAPIError(429, 'RESOURCE_EXHAUSTED'))
    assert 'GEMINI_MODEL' in chatbot.friendly_error(FakeAPIError(404, 'models/x not found'))
    assert 'HTTP 503' in chatbot.friendly_error(FakeAPIError(503, 'UNAVAILABLE'))


def test_unknown_error_is_truncated():
    msg = chatbot.friendly_error(RuntimeError('x' * 1000))
    assert msg.startswith('Could not reach Gemini') and len(msg) < 260
