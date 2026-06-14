import datetime

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openrouter import ChatOpenRouter

from schemas import AnswerQuestion, ReviseAnswer

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast")
parser = JsonOutputToolsParser(return_id=True)
parser_pydentic = PydanticToolsParser(tools=[AnswerQuestion])

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Ты — эксперт-исследователь.
Текущее время: {time}

1. {first_instruction}
2. Проанализируй и критически оцени свой ответ. Будь строг, чтобы добиться максимального улучшения.
3. Предложи поисковые запросы для исследования информации и улучшения твоего ответа.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        (
            "system",
            "Ответь на вопрос пользователя выше, используя требуемый формат.",
        ),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Верни подробный ответ ~250 слов."
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

revise_instructions = """Пересмотри свой предыдущий ответ с учётом новой информации.
    - Используй предыдущую критику, чтобы добавить важные сведения в свой ответ.
        - ТЫ ОБЯЗАН включить в пересмотренный ответ числовые ссылки на источники, чтобы его можно было проверить.
        - Добавь в конец ответа раздел «Список источников» (который не учитывается в ограничении на количество слов). В формате:
            - [1] https://example.com
            - [2] https://example.com
    - Используй предыдущую критику, чтобы убрать из ответа лишнюю информацию и УБЕДИСЬ, что он не превышает 250 слов.
"""

revisor = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")

if __name__ == "__main__":
    human_message = HumanMessage(
        content="Напиши о предметной области проблемы «AI-Powered SOC / "
        "autonomous SOC» (центр безопасности на базе ИИ / автономный центр "
        "безопасности), перечисли стартапы, которые занимаются этим и "
        "привлекли капитал."
    )
    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | parser_pydentic
    )
    res = chain.invoke(input={"messages": [human_message]})
    print(res)
