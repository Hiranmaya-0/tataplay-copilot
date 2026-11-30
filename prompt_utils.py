"""Bridge LangChain messages to the chat client and validate structured replies."""
from collections.abc import Callable
from typing import TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from llm_client import call_llm

Record = TypeVar("Record", bound=BaseModel)
ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def prompt_to_llm(prompt_value):
    """Translate a LangChain prompt value to the chat API's message format."""
    return call_llm([
        {"role": ROLES[message.type], "content": message.content}
        for message in prompt_value.to_messages()
    ])


def parse_with_retry(
    prompt: ChatPromptTemplate,
    fields: dict,
    parser: PydanticOutputParser[Record],
    validate: Callable[[Record], None] | None = None,
) -> tuple[Record | None, int, list[tuple[str, str]]]:
    """Return the validated record, attempts and failed replies with error text."""
    history = []
    failures = []

    def request(prompt_value):
        nonlocal reply
        reply = prompt_to_llm(prompt_value)
        return reply

    reply = ""
    chain = prompt | request | parser
    for attempt in range(1, 4):
        try:
            record = chain.invoke({**fields, "history": history})
            if validate is not None:
                validate(record)
            return record, attempt, failures
        except OutputParserException as error:
            failures.append((reply, str(error)))
            history.extend([AIMessage(content=reply), HumanMessage(content=f"VALIDATION ERROR: {error}")])
    return None, attempt, failures
