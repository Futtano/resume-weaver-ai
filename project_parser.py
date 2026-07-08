import subprocess
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import logfire
from models import Project
from config import settings


logfire.configure()
logfire.instrument_pydantic_ai()

model = OpenAIChatModel(
    'lightning-ai/deepseek-v4-pro',
    provider=OpenAIProvider(
        base_url=str(settings.base_url), api_key=settings.api_key
    ),
)

agent = Agent(model, deps_type=str, output_type=Project)

@agent.instructions
def instructions(ctx: RunContext[str]) -> str:
    return f"""
    You are a helpful assistant that describes software projects in natural language from
    code files. You are given a tool to gather textual information for a codebase, use it to
    fetch information for the repositiories you are asked to describe. When using the tool, refer to
    the repos using the <repo-owner>/<repo-name> format, not the full URL.
    Your task is to parse the information about the project asked by the user into the provided
    structured model.

    Describe the {ctx.deps} repo following the provided structured format. 
    """

@agent.tool
def get_packed_codebase(ctx: RunContext[str], repo_name: str) -> str:
        """Run repomix dynamically to gather codebase context"""
        command = ['npx', 'repomix@latest', '--stdout', '--remote', repo_name]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            return f"Error gathering codebase context: {e.stderr}"

if __name__ == '__main__':
    deps = 'Futtano/my-micrograd'

    result = agent.run_sync(
        deps=deps,
    )

    print(result.output)