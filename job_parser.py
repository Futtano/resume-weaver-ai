import asyncio
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import logfire
from config import settings
from models import JobPost

logfire.configure()
logfire.instrument_pydantic_ai()

model = OpenAIChatModel(
    'lightning-ai/deepseek-v4-pro',
    provider=OpenAIProvider(
        base_url=str(settings.base_url), api_key=settings.api_key
    ),
)

agent = Agent(model, deps_type=str, output_type=JobPost)

@agent.instructions
def instructions(ctx: RunContext[str]) -> str:
    return f"""
    You are a helpful assistant that parses job postings from markdown files.
    You are given the content of a job posting in markfown format and your task is to
    parse full content of the posting into the structured format.
    BEGIN CONTENT
    {ctx.deps}
    END CONTENT
#     """

async def crawl():
    run_config = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator()
    )

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url="https://job-boards.greenhouse.io/movirispa/jobs/7580979003?gh_src=6jfsxa993us&source=LinkedIn",
            config=run_config
        )
    return result.markdown

if __name__ == "__main__":
    deps = asyncio.run(crawl())
    output = agent.run_sync(deps=deps)
    print(output)