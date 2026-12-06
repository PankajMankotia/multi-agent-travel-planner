# Multi-Agent Travel Planner

Ask for a trip in plain English. AI agents search flights and hotels, plan each day, and combine the results into one answer.

Built with LangGraph. Several agents work in parallel, use tools, and share one conversation memory.

## Features

- Sends each request to the right agent
- Runs search and planning at the same time
- Finds real flight and hotel listings through SerpAPI
- Researches trips on the web with Tavily
- Uses a deep research agent for detailed daily plans
- Asks for missing details before searching
- Remembers the conversation while the notebook is running

## Architecture

### Call flow

![Call flow showing the orchestrator, agents, tools, and external APIs](assets/call_flow.jpg)

### LangGraph workflow

This image is generated from the compiled graph.

![LangGraph workflow](assets/architecture.png)

### Summary

```mermaid
flowchart TD
    U[User request] --> O[Orchestrator]
    O -.-> S[Search agent]
    O -.-> P[Planner agent]
    O -.->|Not about travel| Y
    S <--> ST[search_flights / search_hotels<br/>SerpAPI]
    P <--> W[Web search<br/>Tavily]
    P <--> R[Itinerary research agent<br/>Deep Agents]
    R <--> W
    S --> Y[Synthesizer]
    P --> Y
    Y --> A[Final answer]
```

Solid arrows always run. Dotted arrows run only when needed.

### How a request flows

1. **Orchestrator:** reads the question and the earlier conversation. It decides which agents to use and writes a separate query for each one.
2. **Parallel agents:** LangGraph's `Send` starts the chosen agents at the same time.
3. **Tool loops:** each agent calls its tools, reads the results, and repeats until it can answer.
4. **Synthesizer:** waits for every running agent, then combines the results into one answer.
5. **Memory:** the question and the final answer are saved to the conversation for follow-up questions.

### Components

| Part | Type | Tools | Job |
|---|---|---|---|
| Orchestrator | LLM with structured output | None | Chooses agents and writes a query for each |
| Search agent | Tool-calling loop | `search_flights`, `search_hotels` | Finds flights and hotels |
| Planner agent | Tool-calling loop | `tavily_search`, `itinerary_research_subagent` | Answers travel questions and requests daily plans |
| Itinerary research agent | Deep Agents agent | `tavily_search` | Researches and writes daily plans |
| Synthesizer | LLM call | None | Combines the agents' results |

### Tools

| Tool | Service | Returns | Used by |
|---|---|---|---|
| `search_flights` | SerpAPI, Google Flights | Price, airline, flight number, times, duration | Search agent |
| `search_hotels` | SerpAPI, Google Hotels | Name, price per night, rating, reviews, stars | Search agent |
| `tavily_search` | Tavily | Short web results with source links | Planner agent, itinerary research agent |
| `itinerary_research_subagent` | Itinerary research agent | A finished daily plan | Planner agent |

The Tavily tool is created in code as `internet_search`. Agents call it by its tool name, `tavily_search`.

**Why two search services?** Tavily gives the AI short web results that are good for research and advice. It can't reliably give current flight or hotel prices. SerpAPI returns structured listings from Google Flights and Google Hotels.

### Itinerary research agent

The itinerary research agent uses `create_deep_agent()` from LangChain's [Deep Agents](https://github.com/langchain-ai/deepagents) library. A normal agent calls a tool and answers. A deep agent has extra built-in features for longer research:

| Built-in feature | What it does |
|---|---|
| To-do list (`write_todos`) | Breaks the job into steps and tracks them |
| Scratch files | Saves notes during the run so the conversation doesn't get too long |
| Helper agents (`task`) | Can start helper agents for parts of the job |
| Summarizing | Shortens old messages when the conversation gets too long |

The planner agent calls it as the `itinerary_research_subagent` tool. Quick questions use web search directly. Daily plans use the deep agent.

## State

```python
class TravelPlannerState(TypedDict):
    messages:         Annotated[List[AnyMessage], append]           # conversation
    user_query:       str                                           # current question
    tasks:            List[dict]                                    # orchestrator's tasks
    agent_results:    Annotated[List[dict], append_or_reset]        # agents' answers
    final_answer:     str
    search_messages:  Annotated[List[AnyMessage], append_or_reset]  # search agent history
    planner_messages: Annotated[List[AnyMessage], append_or_reset]  # planner agent history
```

| Field | Kept between questions? | Why |
|---|---|---|
| `messages` | Yes | Lets the orchestrator understand follow-up questions |
| `agent_results` | No, cleared each question | Parallel agents add to it at the same time |
| `search_messages`, `planner_messages` | No, cleared each question | Each agent's working history for one question |

`append_or_reset` adds new items. When the orchestrator writes `None`, it clears the list, so an old question's working data can't leak into the next one.

## Design Decisions

| Decision | Reason | Trade-off |
|---|---|---|
| **Orchestrator with parallel agents** using `Send` | Search and planning don't depend on each other, so running them together is faster | Needs a final step to combine the results |
| **One task per agent** | Two tasks for the same agent would mix their histories | Related requests are joined into one query |
| **Synthesizer waits** (`defer=True`) | Agents finish at different times. Waiting means the synthesizer runs once with every result | Final answer waits for the slowest agent |
| **One result skips the combining step** | Saves a model call when only one agent ran | None |
| **Separate history for each agent** | Each agent sees only its own question and tools, so prompts stay short and focused | Agents can't see each other's results |
| **Orchestrator rewrites follow-ups** | Words like "there" are rewritten as full questions, so agents don't need the conversation | Depends on the orchestrator rewriting correctly |
| **Deep agent as a tool** | Detailed research runs only when a daily plan is needed | Daily plans are slower and use more model calls |
| **Pydantic input checks** | Wrong tool inputs are caught early, and the model gets clear field descriptions | Schemas must be kept up to date |
| **Structured orchestrator output** | The orchestrator's choice can be read by code reliably | Needs a model that supports structured output |
| **Ask before searching** | The search agent asks for missing details instead of guessing | Can take an extra turn |
| **Every tool call gets a reply** | A failed or unknown tool returns an error message instead of crashing | The model has to handle the error |
| **Safe error messages** | SerpAPI request URLs contain the API key, so tool errors return only the error type | Less detail for debugging |
| **In-memory checkpointer** | Simple conversation memory, separated by `thread_id` | Memory is lost when the notebook restarts |

## Project Structure

```text
multi-agent-travel-planner/
├── multi_agent_travel_planner.ipynb   # agents, graph, and examples
├── assets/architecture.png            # LangGraph workflow image
├── requirements.txt                   # pinned packages
├── .env.example                       # required key names
└── README.md
```

## Tech Stack

| Area | Tools |
|---|---|
| Agent workflow | LangGraph |
| LLM and tool calling | LangChain, OpenAI (`gpt-5.2`) |
| Deep research | Deep Agents |
| Web search | Tavily |
| Flight and hotel data | SerpAPI |
| Input checks | Pydantic |

## Setup

You need Python 3.11 or newer and keys for OpenAI, Tavily, and SerpAPI. These services may charge for use.

```bash
git clone https://github.com/PankajMankotia/multi-agent-travel-planner.git
cd multi-agent-travel-planner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab multi_agent_travel_planner.ipynb
```

The notebook asks for each key when it runs. You can also set them as environment variables first. See [.env.example](.env.example) for the names. The notebook does not load `.env` files.

## Usage

```python
result = ask(
    "Plan a 5-day trip to London and find me one-way flights from JFK to LHR "
    "and hotels for 1 adult, 1 room, from 2027-02-15 to 2027-02-20.",
    thread_id="london",
)
print(result["final_answer"])

# The same thread_id continues the conversation
ask("What is the best time to visit Alaska?", thread_id="alaska")
ask("What are the major historical sites there?", thread_id="alaska")
```

| Request | Agents used |
|---|---|
| "Find flights from BOS to DXB" | Search agent |
| "What is the best season to visit Boston?" | Planner agent, using web search |
| "Plan a 5-day trip to Tokyo" | Planner agent, using the itinerary research agent |
| "Plan a week in Boston and find hotels under $200 a night" | Both agents, then the synthesizer |

## Limitations

- Prices can change. This project does not book trips.
- Memory is lost when the notebook restarts.
- Hotel prices come from SerpAPI in US dollars and may not include taxes or fees.
- There are no automated tests yet.

## Roadmap

- [ ] Automated tests and answer scoring
- [ ] Permanent memory
- [ ] Web interface
- [ ] Cost and speed tracking
