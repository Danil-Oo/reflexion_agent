from typing import Literal

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from chains import first_responder, revisor
from tool_executor import execute_tools

MAX_ITERATIONS = 2


# "Напишите о проблемной области AI-Powered SOC / автономный SOC, перечислите стартапы, которые этим занимаются и привлекли капитал."
def draft_node(state: MessagesState):
    """Верни первоначальный ответ."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def revise_node(state: MessagesState):
    """Пересмотри ответ на основе результатов использования инструментов."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def event_loop(state: MessagesState) -> Literal["execute_tools", END]:
    """Определи, продолжить или завершить на основе количества итераций."""
    count_tool_visits = sum(
        isinstance(item, ToolMessage) for item in state["messages"]
    )
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"


builder = StateGraph(MessagesState)
builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)
builder.add_edge(START, "draft")
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])

graph = builder.compile()
# print(graph.get_graph().draw_mermaid())

res = graph.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Напиши о проблемной области AI-Powered SOC / автономный SOC, перечисли стартапы, которые этим занимаются и привлекли капитал.",
            }
        ]
    }
)
last_message = res["messages"][-1]
if isinstance(last_message, AIMessage) and last_message.tool_calls:
    print(last_message.tool_calls[0]["args"]["answer"])
print(res)
