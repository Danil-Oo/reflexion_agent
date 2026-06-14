from pydantic import BaseModel, Field


class Reflection(BaseModel):
    missing: str = Field(description="Критика о том, какая информация упущена")
    superfluous: str = Field(
        description="Критика о том, какая информация излишняя"
    )


class AnswerQuestion(BaseModel):
    """Ответ на вопрос"""

    answer: str = Field(description="~250 слов детального ответа на вопрос.")
    reflection: Reflection = Field(
        description="Твой анализ (рефлексия) первоначального ответа."
    )
    search_queries: list[str] = Field(
        description="1–3 поисковых запроса для исследования улучшений, которые устранят критику твоего текущего ответа."
    )


class ReviseAnswer(AnswerQuestion):
    """Пересмотри свой первоначальный ответ на свой вопрос."""

    references: list[str] = Field(
        description="Ссылки, обосновывабщие твой обновленный ответ"
    )
