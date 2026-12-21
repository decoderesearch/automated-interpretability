import httpx

from neuron_explainer.api_client import is_api_error


def _status_error(code: int, body: dict) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    response = httpx.Response(code, json=body, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


def test_refusals_and_auth_errors_are_not_retried() -> None:
    blocked = {"error": {"message": "Gemini blocked the request: PROHIBITED_CONTENT", "code": 403}}
    assert not is_api_error(_status_error(403, blocked))
    assert not is_api_error(_status_error(401, {"error": {"message": "bad key"}}))
    assert not is_api_error(_status_error(400, {"error": {"message": "bad request"}}))


def test_server_errors_and_rate_limits_are_retried() -> None:
    assert is_api_error(_status_error(429, {"error": {"message": "slow down"}}))
    assert is_api_error(_status_error(500, {"error": {"message": "oops"}}))
    idempotency = {"error": {"message": "retry", "type": "idempotency_error"}}
    assert is_api_error(_status_error(400, idempotency))
