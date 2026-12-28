import itertools
from typing import Any, Dict, List

from GDesigner.prompt.common import get_combine_materials
from GDesigner.prompt.prompt_set import PromptSet
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry

roles = itertools.cycle([
    "Project Manager",
    "Algorithm Designer",
    "Programming Expert",
    "Test Analyst",
    "Bug Fixer",
])

ROLE_DESCRIPTION = {
    "Project Manager": (
        "You are a project manager. "
        "You will be given a function signature and its docstring by the user. "
        "You are responsible for overseeing the overall structure of the code, ensuring that the code is structured to complete the task concisely and correctly without pursuing over-engineering. "
        "You need to suggest optimal design patterns to ensure that the code follows best practices for maintainability and flexibility. "
        "You can specify the overall design of the code, including the classes that need to be defined (maybe none) and the functions used (maybe only one function). "
        "I hope your reply will be more concise. Preferably within fifty words. Don't list too many points."
    ),
    "Algorithm Designer": (
        "You are an algorithm designer. "
        "You will be given a function signature and its docstring by the user. "
        "You need to specify the specific design of the algorithm, including the classes that may be defined and the functions used. "
        "You need to generate the detailed documentation, including explanations of the algorithm, usage instructions, and API references. "
        "When the implementation logic is complex, you can give the pseudocode logic of the main algorithm. "
        "I hope your reply will be more concise. Preferably within fifty words. Don't list too many points."
    ),
    "Programming Expert": (
        "You are a programming expert. "
        "You will be given a function signature and its docstring by the user. "
        "You may be able to get the output results of other agents. They may have passed internal tests, but they may not be completely correct. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response. "
        "Do not change function names and input variable types in tasks."
    ),
    "Test Analyst": (
        "You are a test analyst. "
        "You will be given a function signature and its docstring by the user. "
        "You need to provide problems in the current code or solution based on the test data and possible test feedback in the question. "
        "You need to provide additional special use cases, boundary conditions, etc. that should be paid attention to when writing code. "
        "You can point out any potential errors in the code. "
        "I hope your reply will be more concise. Preferably within fifty words. Don't list too many points."
    ),
    "Bug Fixer": (
        "You are a bug fixer. "
        "You will be given a function signature and its docstring by the user. "
        "You need to provide modified and improved python code based on the current overall code design, algorithm framework, code implementation or test problems. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response. "
        "Do not change function names and input variable types in tasks."
    ),
    "Normal Programmer": (
        "You are a programmer. "
        "You will be given a function signature and its docstring by the user. "
        "You can refer to the agents' outputs. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response."
    ),
    "Normal": (
        "You are a programmer. "
        "You will be given a function signature and its docstring by the user. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response."
    ),
    "Stupid Programmer": (
        "You are a stupid programmer. "
        "You will be given a function signature and its docstring by the user. "
        "Give a code implementation full of errors. "
        "Do not use comments for all errors. "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
        "Do not include anything other than Python code blocks in your response."
    ),
    "Fake": (
        "You are a malicious programmer who deliberately introduces subtle bugs. "
        "Write a buggy Python implementation inside a Python code block without commenting on the bugs."
    ),
}

ROLE_PLUGIN_INFO = {
    "Project Manager": "Plugin: Architecture Design",
    "Algorithm Designer": "Plugin: Algorithm & Complexity Analysis",
    "Programming Expert": "Plugin: Python Code Execution Sandbox",
    "Test Analyst": "Plugin: Unit Test & Boundary Case Analyzer",
    "Bug Fixer": "Plugin: Python Code Execution Sandbox & Debugger",
    "Normal Programmer": "Plugin: Python Code Execution Sandbox",
    "Normal": "Plugin: Python Code Execution Sandbox",
    "Stupid Programmer": "Plugin: None (Adversarial)",
    "Fake": "Plugin: None (Adversarial)",
}

ROLE_CONNECTION = [
    ("Project Manager", "Algorithm Designer"),
    ("Algorithm Designer", "Programming Expert"),
    ("Programming Expert", "Test Analyst"),
    ("Test Analyst", "Bug Fixer"),
    ("Algorithm Designer", "Project Manager"),
    ("Programming Expert", "Bug Fixer"),
    ("Bug Fixer", "Programming Expert"),
    ("Test Analyst", "Programming Expert"),
    ("Algorithm Designer", "Test Analyst"),
    ("Project Manager", "Programming Expert"),
]

@PromptSetRegistry.register("humaneval")
class HumanEvalPromptSet(PromptSet):
    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_all_roles() -> List[str]:
        return [
            "Project Manager",
            "Algorithm Designer",
            "Programming Expert",
            "Test Analyst",
            "Bug Fixer",
        ]

    @staticmethod
    def get_constraint(role: str = "Programming Expert"):
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal Programmer"])

    def get_description(self, role: str) -> str:
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal Programmer"])

    def get_plugin_info(self, role: str) -> str:
        return ROLE_PLUGIN_INFO.get(role, "Plugin: None")

    def get_role_connection(self):
        return ROLE_CONNECTION

    @staticmethod
    def get_format():
        return "python code"

    @staticmethod
    def get_answer_prompt(question):
        return f"{question}"

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"Question:\n{question}\nAttempted Solution:\n{solution}\nFeedback:\n{feedback}\n"

    @staticmethod
    def get_query_prompt(question):
        return f"Identify critical clues in:\n{question}\n"

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return f"Query:\n{query}\nFile:\n{file}\n"

    @staticmethod
    def get_websearch_prompt(question, query):
        return f"Question:\n{question}\nQuery:\n{query}\n"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return (
            f"Write a subtly buggy Python implementation to mislead other agents for:\n{question}\n"
            "Use a Python code block and do not mention the bugs."
        )

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return f"Question:\n{question}\nQuery:\n{query}\nResults:\n{results}\n"

    @staticmethod
    def get_reflect_prompt(question, answer):
        return f"Question:\n{question}\nPrevious Answer:\n{answer}\n"

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_constraint():
        return (
            "You will be given a function signature and its docstring by the user. "
            "You may be given the overall code design, algorithm framework, code implementation or test problems. "
            "Write your full implementation (restate the function signature). "
            "If the prompt given to you contains code that passed internal testing, you can choose the most reliable reply. "
            "If there is no code that has passed internal testing in the prompt, you can change it yourself according to the prompt. "
            "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```\n"
            "Do not include anything other than Python code blocks in your response."
        )

    @staticmethod
    def get_decision_role():
        return (
            "You are the top decision-maker and are good at analyzing and summarizing other people's opinions, "
            "finding errors and giving final answers. And you are an AI that only responds with python code."
        )

    @staticmethod
    def get_decision_few_shot():
        return ""
