"""Run the ATT&CK pipeline with a user-configured Chat Completions API."""

import json
import os
import sys
import warnings
from functools import partial
from getpass import GetPassWarning, getpass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from answer_question import main

DEFAULT_MAX_OUTPUT_TOKENS = 4096


class NoRedirect(HTTPRedirectHandler):
    # A redirect must not forward the provider's API key to another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(endpoint, payload, api_key):
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as error:
        hints = {
            401: "Проверь API_KEY или введённый ключ.",
            403: "Проверь права ключа и доступ к API.",
            404: "Проверь адрес API, название модели и доступ к ней.",
            429: "Проверь лимиты запросов и баланс проекта.",
        }
        hint = hints.get(error.code, "Проверь адрес API и настройки провайдера.")
        raise RuntimeError(f"API вернул HTTP {error.code}. {hint}") from None
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Не удалось получить ответ API. Проверь подключение.") from error
    except ValueError as error:
        raise RuntimeError("API вернул некорректный JSON.") from error


def generation_limit_message(max_output_tokens):
    return (f"Ответ API достиг лимита генерации ({max_output_tokens} токенов). "
            "Увеличь LLM_API_MAX_OUTPUT_TOKENS в пределах лимита модели.")


def compatible_chat(system_prompt, user_text, *, model, num_ctx, num_predict, endpoint, api_key,
                    max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_output_tokens,
        "stream": False,
    }
    data = post_json(endpoint, payload, api_key)
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("API вернул ответ в неожиданном формате.") from error
    if not isinstance(choice, dict):
        raise RuntimeError("API вернул ответ в неожиданном формате.")
    if choice.get("finish_reason") == "length":
        raise RuntimeError(generation_limit_message(max_output_tokens))
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("API не вернул текстовый ответ.")
    return text.strip()


def configure_chat(*, base_url=None, allow_prompt=True):
    try:
        max_output_tokens = int(os.environ.get("LLM_API_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS))
    except ValueError:
        raise ValueError("LLM_API_MAX_OUTPUT_TOKENS должна быть положительным целым числом.") from None
    if max_output_tokens < 1:
        raise ValueError("LLM_API_MAX_OUTPUT_TOKENS должна быть положительным целым числом.")

    if base_url is None:
        base_url = os.environ.get("LLM_API_BASE_URL", "").strip()
        if not base_url and allow_prompt:
            print("Базовый HTTPS-адрес API: ", end="", file=sys.stderr, flush=True)
            base_url = input().strip()
    if not base_url:
        raise ValueError("Укажи базовый HTTPS-адрес через LLM_API_BASE_URL.")

    url = urlsplit(base_url)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Задай LLM_API_BASE_URL как базовый HTTPS-адрес API без учётных данных.")
    endpoint = base_url.rstrip("/") + "/chat/completions"

    api_key = os.environ.get("API_KEY", "").strip()
    if not api_key and allow_prompt:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            try:
                api_key = getpass("Ключ API (API_KEY): ").strip()
            except GetPassWarning:
                raise ValueError("Скрытый ввод недоступен. Задай переменную окружения API_KEY.") from None
    if not api_key:
        raise ValueError("Введи ключ или задай переменную окружения API_KEY.")

    return partial(compatible_chat, endpoint=endpoint, api_key=api_key,
                   max_output_tokens=max_output_tokens)


def run():
    main(provider="Chat Completions API", configure_chat=configure_chat)


if __name__ == "__main__":
    run()
