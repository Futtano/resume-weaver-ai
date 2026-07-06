import os
import pymupdf4llm
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from models import Resume
import logfire

logfire.configure()
logfire.instrument_pydantic_ai()

API_KEY = os.getenv('OPENAI_API_KEY')
BASE_URL = os.getenv('BASE_URL')

model = OpenAIChatModel(
    'lightning-ai/deepseek-v4-pro',
    provider=OpenAIProvider(
        base_url=BASE_URL, api_key=API_KEY
    ),
)
agent = Agent(model, deps_type=str, output_type=Resume)

@agent.instructions
def instructions(ctx: RunContext[str]) -> str:
    return f"""
    You are a helpful assistant that parses the text of a resume and extracts the relevant information.
    You will be given a text of a resume and you will need to extract all the information into the provided schema.
    Here is the resume text content:
    BEGIN RESUMECONTENT
    {ctx.deps}
    END RESUME CONTENT
    """

deps = pymupdf4llm.to_text("resume_NiCE_AI_Engineer.pdf")

output = agent.run_sync("Parse the resume into the provided schema and return the result", deps=deps)
print(output)

