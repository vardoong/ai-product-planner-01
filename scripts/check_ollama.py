"""Verify that the local Ollama model can answer a Korean prompt."""

import sys

import httpx
from ollama import Client, ResponseError

HOST = "http://127.0.0.1:11434"
MODEL = "qwen3:4b"
PROMPT = "서비스 기획서의 목적을 한국어 한 문장으로 설명해 줘."


def main() -> int:
    client = Client(host=HOST, timeout=90.0)
    try:
        response = client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            stream=False,
            think=False,
        )
    except (ConnectionError, httpx.ConnectError):
        print(f"Ollama 서버에 연결할 수 없습니다. ({HOST})", file=sys.stderr)
        return 1
    except httpx.TimeoutException:
        print("Ollama 응답 시간이 90초를 초과했습니다.", file=sys.stderr)
        return 3
    except ResponseError as error:
        if error.status_code == 404 and "model" in error.error.lower():
            print(f"모델을 찾을 수 없습니다. ollama pull {MODEL}", file=sys.stderr)
            return 2
        print(f"Ollama API 오류 ({error.status_code}) {error.error}", file=sys.stderr)
        return 4

    answer = response.message.content or ""
    # Some Ollama model templates include reasoning in the content field.
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1]
    answer = answer.strip()
    if not any("가" <= character <= "힣" for character in answer):
        print("응답에서 한글을 찾을 수 없습니다.", file=sys.stderr)
        return 5
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
