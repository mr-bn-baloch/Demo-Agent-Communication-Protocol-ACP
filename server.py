import os
from dotenv import load_dotenv
from crewai import Crew, Task, Agent
from crewai_tools import ScrapeWebsiteTool
from collections.abc import AsyncGenerator
from acp_sdk.models import Message, MessagePart
from acp_sdk.server import Context, RunYield, RunYieldResume, Server

load_dotenv()
llm = os.getenv('OPENAI_MODEL_NAME')

server = Server()

@server.agent()
async def content_writer(input: list[Message], context: Context) -> AsyncGenerator[RunYield, RunYieldResume]:
    """The content writer agent that writes content for the website."""

    # 1. Extract input
    website_url = input[0].parts[0].content.strip()

    # 2. Define agent
    content_writer = Agent(
        role="Content Writer",
        goal=f"Write content for the website {website_url}",
        backstory="You are a content writer who writes content for the website",
        verbose=True,
        allow_delegate=False,
        max_iterations=3,
        max_tokens=1000,
        llm=llm,
        tools=[ScrapeWebsiteTool()]
    )

    # 3. Define task
    content_writer_task = Task(
        description=f"Write content for the website {website_url}",
        expected_output="A content for the website",
        output_file="content.md",
        agent=content_writer
    )

    # 4. Run the crew with input
    crew = Crew(
        agents=[content_writer],
        tasks=[content_writer_task],
        verbose=True,
    )

    result = crew.kickoff(inputs={'website_url': website_url})

    # 5. Return result to client
    yield RunYield(outputs=[
        Message(
            parts=[
                MessagePart(content=result.raw)
            ]
        )
    ])


if __name__ == "__main__":
    server.run()
