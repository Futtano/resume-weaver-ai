import asyncio
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from pydantic_ai import Agent, RunContext, UsageLimits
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
    You are a helpful assistant that parses content of job postings taken from the internet.
    Use the available tools to gather the content of the job postings when you are provided
    their URLs.

    Job post URL: {ctx.deps}
#     """

@agent.tool
async def get_job_post_markdown(ctx: RunContext[str], url: str) -> str:
    """Returns the content of a job posting from a URL in a Markdown format"""
    run_config = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator()
    )

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url=url,
            config=run_config
        )
    return result.markdown

if __name__ == "__main__":
    deps = 'https://almaviva.intervieweb.it/annunci.php?l=ai-engineer-133435&lang=it&d=linkedinJW'
    output = agent.run_sync(
        "Parse the information of the job postings into the provided structured format.",
        deps=deps,
        usage_limits=UsageLimits(request_limit=5),
        )
    print(output)