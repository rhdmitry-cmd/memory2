import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

DB_PATH = "memory.db"
BASE_URL = "https://api.proxyapi.ru/openai/v1"
MODEL = "gpt-4o"


class Mode:
    SHORT = "short"
    LONG = "long"
    SHORT_LOCAL = "short_local"


@dataclass
class ContextItem:
    request_thesis: str
    response_thesis: str
    created_at: str


def init_db(db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                request_thesis TEXT NOT NULL,
                response_thesis TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def add_context_item(user_id: str, request_thesis: str, response_thesis: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO context (user_id, request_thesis, response_thesis, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, request_thesis, response_thesis, datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_context_items(user_id: str, limit: int = 20) -> List[ContextItem]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT request_thesis, response_thesis, created_at
            FROM context
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    items = [
        ContextItem(request_thesis=row[0], response_thesis=row[1], created_at=row[2])
        for row in rows
    ]
    return list(reversed(items))


def clear_context(user_id: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM context WHERE user_id = ?", (user_id,))
        conn.commit()


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def make_thesis(text: str, max_len: int = 200) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def build_local_context_prompt(items: List[ContextItem]) -> str:
    if not items:
        return "Контекст отсутствует."
    lines = ["Краткий контекст из предыдущих запросов:"]
    for item in items:
        lines.append(f"- Запрос: {item.request_thesis}")
        lines.append(f"  Ответ: {item.response_thesis}")
    return "\n".join(lines)


def create_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Не найден OPENAI_API_KEY в .env")
    return OpenAI(api_key=api_key, base_url=BASE_URL)


def respond_short(client: OpenAI, user_text: str) -> str:
    response = client.responses.create(model=MODEL, input=user_text)
    return response.output_text.strip()


def respond_long(client: OpenAI, messages: List[dict]) -> str:
    chat_completion = client.chat.completions.create(model=MODEL, messages=messages)
    return chat_completion.choices[0].message.content.strip()


def respond_short_local(
    client: OpenAI,
    user_id: str,
    user_text: str,
    context_limit: int = 20,
) -> str:
    context_items = get_context_items(user_id, limit=context_limit)
    context_prompt = build_local_context_prompt(context_items)
    messages = [
        {
            "role": "system",
            "content": (
                "Ты чат-бот. Используй краткий контекст ниже для ответа. "
                "Если контекст не помогает, отвечай как обычно.\n\n"
                f"{context_prompt}"
            ),
        },
        {"role": "user", "content": user_text},
    ]
    response_text = respond_long(client, messages)
    add_context_item(
        user_id=user_id,
        request_thesis=make_thesis(user_text),
        response_thesis=make_thesis(response_text),
    )
    return response_text


def print_help() -> None:
    print(
        "Команды:\n"
        "  /mode short        - краткосрочная память (responses API)\n"
        "  /mode long         - долгосрочная память (chat.completions)\n"
        "  /mode short_local  - краткосрочная память с локальным контекстом\n"
        "  /context           - показать локальный контекст пользователя\n"
        "  /reset             - сбросить локальный контекст пользователя\n"
        "  /help              - показать команды\n"
        "  /exit              - выход\n"
    )


def main() -> None:
    load_dotenv()
    init_db()
    client = create_client()

    user_id = input("Введите user_id: ").strip() or "default"
    mode = Mode.SHORT
    messages: List[dict] = []

    print("Чат-бот запущен. По умолчанию: short.")
    print_help()

    while True:
        user_text = input("\nВы: ").strip()
        if not user_text:
            continue

        if user_text.startswith("/"):
            command = user_text.lower().strip()
            if command == "/exit":
                break
            if command == "/help":
                print_help()
                continue
            if command.startswith("/mode"):
                parts = command.split()
                if len(parts) == 2 and parts[1] in {
                    Mode.SHORT,
                    Mode.LONG,
                    Mode.SHORT_LOCAL,
                }:
                    mode = parts[1]
                    if mode != Mode.LONG:
                        messages = []
                    print(f"Режим переключен на: {mode}")
                else:
                    print("Неизвестный режим. Используй: short, long, short_local")
                continue
            if command == "/reset":
                clear_context(user_id)
                print("Локальный контекст очищен.")
                continue
            if command == "/context":
                items = get_context_items(user_id)
                if not items:
                    print("Контекст пуст.")
                else:
                    print(build_local_context_prompt(items))
                continue

            print("Неизвестная команда. /help для списка.")
            continue

        if mode == Mode.SHORT:
            reply = respond_short(client, user_text)
        elif mode == Mode.LONG:
            messages.append({"role": "user", "content": user_text})
            reply = respond_long(client, messages)
            messages.append({"role": "assistant", "content": reply})
        else:
            reply = respond_short_local(client, user_id, user_text)

        print(f"Бот: {reply}")


if __name__ == "__main__":
    main()
