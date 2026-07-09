import subprocess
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

agent = Agent(model, output_type=Project)

@agent.instructions
def instructions(ctx: RunContext) -> str:
    return f"""
    You are a helpful assistant that describes software projects in natural language from
    code files. You MUST call the get_packed_codebase tool first to fetch the repository
    contents before producing any structured output. Never guess or use schema placeholder
    text — only fill fields with facts from the fetched codebase.
    When using the tool, refer to repos using the <repo-owner>/<repo-name> format, not the full URL.
    Your task is to parse the information about the project asked by the user into the provided
    structured model.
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
            output = result.stdout
            max_chars = 80_000
            if len(output) > max_chars:
                output = output[:max_chars] + "\n... [truncated for context limit]"
            return output
        except subprocess.CalledProcessError as e:
            return f"Error gathering codebase context: {e.stderr}"

if __name__ == '__main__':
    deps = 'Futtano/my-micrograd'

    result = agent.run_sync(
    )

    print(result.output)
