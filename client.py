import asyncio

from acp_sdk.client import Client
from acp_sdk.models import Message, MessagePart

async def test_client(url) -> None:
    async with Client(base_url="http://localhost:8000") as client:
        run = await client.run_sync(
            agent="content_writer",
            input=[
                Message(
                    parts=[MessagePart(content=url, content_type="text/plain")]
                )
            ],
        )
        print(run.output)

if __name__ == "__main__":
    asyncio.run(test_client('https://temp-mail.org/en/'))