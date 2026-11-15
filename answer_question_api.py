"""Run the ATT&CK pipeline with Responses API or compatible Chat Completions."""

import json
import os
import sys
from functools import partial
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from answer_question import main

DEFAULT_MODEL = "gpt-5-mini"
RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MAX_OUTPUT_TOKENS = 4096


class NoRedirect(HTTPRedirectHandler):
    # A redirect must not forward the provider's API key to another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(endpoint, payload, key_variable):
    api_key = os.environ.get(key_variable, "").strip()
    if not api_key:
        raise RuntimeError(f"Задай переменную окружения {key_variable}.")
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
            401: f"Проверь {key_variable}.",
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


def openai_chat(system_prompt, user_text, *, model, num_ctx, num_predict,
                max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS):
    payload = {
        "model": model,
        "instructions": system_prompt,
        "input": user_text,
        # The output budget also includes reasoning tokens on reasoning models.
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    data = post_json(RESPONSES_URL, payload, "OPENAI_API_KEY")

    if isinstance(data, dict) and data.get("status") == "incomplete":
        details = data.get("incomplete_details") or {}
        if details.get("reason") == "max_output_tokens":
            raise RuntimeError(generation_limit_message(max_output_tokens))
    if not isinstance(data, dict) or data.get("status") != "completed":
        raise RuntimeError("OpenAI API не завершил генерацию ответа.")

    text = "\n".join(
        part["text"]
        for item in data.get("output", []) if item.get("type") == "message"
        for part in item.get("content", []) if part.get("type") == "output_text"
    ).strip()
    if not text:
        raise RuntimeError("OpenAI API не вернул текстовый ответ.")
    return text


def generation_limit_message(max_output_tokens):
    return (f"Ответ API достиг лимита генерации ({max_output_tokens} токенов). "
            "Увеличь LLM_API_MAX_OUTPUT_TOKENS в пределах лимита модели.")


def compatible_chat(system_prompt, user_text, *, model, num_ctx, num_predict, endpoint,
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
    data = post_json(endpoint, payload, "LLM_API_KEY")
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


def run():
    try:
        max_output_tokens = int(os.environ.get("LLM_API_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS))
    except ValueError:
        raise ValueError("LLM_API_MAX_OUTPUT_TOKENS должна быть положительным целым числом.") from None
    if max_output_tokens < 1:
        raise ValueError("LLM_API_MAX_OUTPUT_TOKENS должна быть положительным целым числом.")

    base_url = os.environ.get("LLM_API_BASE_URL", "").strip()
    if not base_url:
        main(provider="OpenAI API", default_model=DEFAULT_MODEL,
             chat=partial(openai_chat, max_output_tokens=max_output_tokens))
        return

    url = urlsplit(base_url)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Задай LLM_API_BASE_URL как базовый HTTPS-адрес API без учётных данных.")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    main(provider="Chat Completions API", default_model=None,
         chat=partial(compatible_chat, endpoint=endpoint, max_output_tokens=max_output_tokens))


if __name__ == "__main__":
    try:
        run()
    except ValueError as error:
        sys.exit(f"Ошибка: {error}")
