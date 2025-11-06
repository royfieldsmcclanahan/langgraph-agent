import os
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# Step 1: Define tools and model
from langchain.tools import tool


# We are not using chat model, we will run a LLM locally
# from langchain.chat_models import init_chat_model
# model = init_chat_model("claude-sonnet-4-5-20250929", temperature=0)

from transformers import pipeline
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

model = 'meta-llama/Llama-3.1-8B-Instruct'

pipe = pipeline(
    "text-generation", model=model, tokenizer=model, max_new_tokens=256, token=hf_token
)

llm = HuggingFacePipeline(pipeline=pipe)
chat_model = ChatHuggingFace(llm=llm)


# Define tools
@tool
def get_complaint(a: int, b: int) -> float:
    """Return a complaint as a string."""
    return "Man I hate my job!"


import requests


@tool
def get_joke(category: str) -> str:
    """Fetch a joke from the JokeAPI in the given category."""
    url = f"https://v2.jokeapi.dev/joke/{category}"
    resp = requests.get(url)
    data = resp.json()
    if data["type"] == "single":
        return data["joke"]
    else:
        return f"{data['setup']} ... {data['delivery']}"


# Augment the LLM with tools
tools = [get_complaint, get_joke]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = chat_model.bind_tools(tools)

# Step 2: Define state

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# Step 3: Define model node
from langchain.messages import SystemMessage

from langchain.messages import ToolMessage


def parse_tool_calls(text: str):
    """Parse raw LLM output for tool calls in [TOOL:...] format."""
    calls = []
    for line in text.splitlines():
        if line.startswith("[TOOL:"):
            # Strip brackets
            inner = line[6:-1]
            # Split name and args
            parts = inner.split(",", 1)
            name = parts[0]
            args = {}
            if len(parts) > 1:
                for arg in parts[1].split(","):
                    key, val = arg.split("=")
                    args[key.strip()] = val.strip()
            calls.append({"name": name, "args": args, "id": f"id_{len(calls)}"})
    return calls


def llm_call(state: dict):
    """LLM decides whether to call a tool or not"""
    msg = model_with_tools.invoke(
        [
            SystemMessage(
                content="""You are a helpful assistant that can call the following tools:
1. get_joke(category: str)
2. get_complaint()

When you want to call a tool, output:
[TOOL:tool_name,arg1=value1,arg2=value2]

Otherwise, reply normally."""
            )
        ]
        + state["messages"]
    )

    msg.tool_calls = parse_tool_calls(msg.content)

    print('msg.content', msg.tool_calls)
    print('msg.tool_calls', msg.tool_calls)

    return {
        "messages": [msg],
        "llm_calls": state.get('llm_calls', 0) + 1,
        "tool_called": bool(msg.tool_calls),
    }


# Step 4: Define tool node

from langchain.messages import ToolMessage


def tool_node(state: dict):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        print('tools_by_name[tool_call["name"]]', tools_by_name[tool_call["name"]])

        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}


# Step 5: Define logic to determine whether to end

from typing import Literal
from langgraph.graph import StateGraph, START, END


# Conditional edge function to route to the tool node or end based upon whether the LLM made a tool call
def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


# Step 6: Build agent

# Build workflow
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
agent = agent_builder.compile()


from IPython.display import Image, display

# Show the agent
display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

# Invoke
from langchain.messages import HumanMessage

messages = [HumanMessage(content="Tell me a joke, a complaint, or both!")]
messages = agent.invoke({"messages": messages})
for m in messages["messages"]:
    m.pretty_print()
