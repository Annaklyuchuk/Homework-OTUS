#!/usr/bin/env python3
"""Генерация сценариев регистрации через локальный API Ollama."""

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ASSUMPTIONS = (
    "Все три поля обязательны. Пароль и подтверждение должны совпадать. "
    "Непустое имя и непустой совпадающий пароль допустимы. "
    "Ограничения длины, состава символов и уникальности имени не заданы "
    "и не проверяются. Это учебные допущения, а не требования из задания."
)


def scenario_count(value):
    count = int(value)
    if count < 2:
        raise argparse.ArgumentTypeError(
            "Укажите минимум 2 сценария, чтобы включить оба типа."
        )
    return count


def response_schema(count):
    text = {"type": "string", "minLength": 1}
    fields = {
        "title": text,
        "type": {"type": "string", "enum": ["positive", "negative"]},
        "preconditions": text,
        "steps": {"type": "array", "items": text, "minItems": 1},
        "expected_result": text,
    }
    return {
        "type": "object",
        "properties": {
            "scenarios": {
                "type": "array", "minItems": count, "maxItems": count,
                "items": {
                    "type": "object", "properties": fields,
                    "required": list(fields), "additionalProperties": False,
                },
            }
        },
        "required": ["scenarios"],
        "additionalProperties": False,
    }


def validate_result(data, count):
    scenarios = data.get("scenarios") if isinstance(data, dict) else None
    if not isinstance(scenarios, list) or len(scenarios) != count:
        raise ValueError(f"Модель должна вернуть ровно {count} сценариев.")
    types = set()
    for item in scenarios:
        if not isinstance(item, dict):
            raise ValueError("Сценарий должен быть объектом JSON.")
        for field in ("title", "preconditions", "expected_result"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"В сценарии отсутствует поле {field}.")
        steps = item.get("steps")
        if not isinstance(steps, list) or not steps or any(
            not isinstance(step, str) or not step.strip() for step in steps
        ):
            raise ValueError("В сценарии отсутствуют непустые шаги.")
        if item.get("type") not in ("positive", "negative"):
            raise ValueError("Неизвестный тип сценария.")
        types.add(item["type"])
    if types != {"positive", "negative"}:
        raise ValueError("Модель должна включить позитивные и негативные сценарии.")
    return scenarios


def generate(count, model, host, timeout):
    schema = response_schema(count)
    prompt = (
        f"Ты QA-инженер. Составь ровно {count} разных сценариев тестирования "
        "формы регистрации: имя пользователя, пароль, подтверждение пароля, "
        "кнопка «Зарегистрировать». Все описания пиши на русском языке. "
        "Обязательно включи минимум один позитивный и один негативный сценарий. "
        "В шагах укажи конкретные входные данные для каждого поля "
        "(для пустого значения явно напиши «оставить пустым») и нажатие кнопки. "
        "Укажи проверяемый ожидаемый результат и предусловия. "
        "Предусловие: пользователь не авторизован, форма доступна. "
        "Тестовые данные указывай в шагах, а не в предусловиях. "
        "Не вводи текст 'оставить пустым' в поле: это инструкция не заполнять поле. "
        "Успех означает создание учётной записи пользователя. При отказе "
        "учётная запись не создаётся, показывается ошибка соответствующего поля. "
        "Используй первые N проверок из списка, где N — запрошенное количество: "
        "1) успешная регистрация; 2) несовпадающие непустые пароли; "
        "3) пустое имя при совпадающих непустых паролях; "
        "4) пустой пароль при непустых имени и подтверждении; "
        "5) пустое подтверждение при непустых имени и пароле. "
        "Если нужно больше пяти, добавь отдельные проверки комбинаций пустых полей. "
        "Не повторяй одинаковые проверки под разными названиями. "
        f"Допущения: {ASSUMPTIONS} "
        "Верни JSON по схеме: " + json.dumps(schema, ensure_ascii=False)
    )
    payload = {
        "model": model, "prompt": prompt, "format": schema, "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    request = Request(
        host.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if not isinstance(result, dict) or result.get("done") is not True:
        raise ValueError("Ollama вернул незавершённый или некорректный ответ.")
    if result.get("error"):
        raise ValueError(str(result["error"]))
    content = result.get("response")
    if not isinstance(content, str):
        raise ValueError("В ответе Ollama отсутствует текст генерации.")
    return validate_result(json.loads(content), count)


def render_markdown(scenarios, model):
    lines = [
        "# Тестовые сценарии: регистрация пользователя", "",
        f"Модель Ollama: `{model}`. Количество сценариев: {len(scenarios)}.",
        "", "## Учебные допущения", "", ASSUMPTIONS, "",
    ]
    for number, item in enumerate(scenarios, 1):
        kind = "Позитивный" if item["type"] == "positive" else "Негативный"
        lines += [
            f"## TC-{number:03d}. {item['title']}", "",
            f"**Тип:** {kind}", "",
            f"**Предусловия:** {item['preconditions']}", "", "**Шаги:**", "",
        ]
        lines += [f"{index}. {step}" for index, step in enumerate(item["steps"], 1)]
        lines += ["", f"**Ожидаемый результат:** {item['expected_result']}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=scenario_count, help="Количество сценариев (от 2)")
    parser.add_argument("--model", default="qwen2.5:3b", help="Модель Ollama")
    parser.add_argument("--host", default="http://localhost:11434", help="Адрес Ollama")
    parser.add_argument("--output", type=Path, default=Path("scenarios.md"))
    parser.add_argument("--timeout", type=int, default=600, help="Таймаут в секундах")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("Таймаут должен быть положительным.")
    try:
        scenarios = generate(args.count, args.model, args.host, args.timeout)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_markdown(scenarios, args.model), encoding="utf-8")
    except HTTPError as error:
        print(f"Ошибка HTTP {error.code}. Проверьте модель: ollama pull {args.model}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError) as error:
        print(f"Ollama недоступен или истёк таймаут: {error}. Запустите ollama serve.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    print(f"Сохранено {len(scenarios)} сценариев: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
