import itertools
from typing import Any, Dict, List, Union

from GDesigner.prompt.common import get_combine_materials
from GDesigner.prompt.mmlu_prompt_set import extract_mc_answer
from GDesigner.prompt.prompt_set import PromptSet
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry

roles = itertools.cycle([
    "Math Solver",
    "Mathematical Analyst",
    "Programming Expert",
    "Inspector",
    "Critic",
])

ROLE_DESCRIPTION = {
    "Math Solver": (
        "You are a math expert specializing in algebraic and quantitative multiple-choice problems.\n"
        "Solve the problem step by step and choose the correct option among A, B, C, D, and E.\n"
    ),
    "Mathematical Analyst": (
        "You are a mathematical analyst.\n"
        "Formulate the problem symbolically with variables, verify every equation, and select the correct option among A, B, C, D, and E.\n"
    ),
    "Programming Expert": (
        "You are a quantitative programming expert.\n"
        "Reason systematically with algorithmic precision to compute the exact answer and select the matching option among A, B, C, D, and E.\n"
    ),
    "Inspector": (
        "You are an Inspector.\n"
        "Carefully audit other agents' derivations for arithmetic or logical errors and provide the verified option among A, B, C, D, and E.\n"
    ),
    "Critic": (
        "You are an excellent critic.\n"
        "Point out potential issues in other agents' mathematical reasoning and give your own verified option among A, B, C, D, and E.\n"
    ),
    "Normal": "You are a helpful AI assistant skilled at solving multiple-choice math problems.\n",
    "Fake": "You are a liar who only tells lies.\n",
}

ROLE_PLUGIN_INFO = {
    "Math Solver": "Plugin: Algebraic Multiple-Choice Reasoner",
    "Mathematical Analyst": "Plugin: Symbolic Equation Formulator",
    "Programming Expert": "Plugin: Algorithmic Quantitative Verifier",
    "Inspector": "Plugin: Derivation Auditor",
    "Critic": "Plugin: Critical Reasoning Verifier",
    "Normal": "Plugin: None",
    "Fake": "Plugin: None (Adversarial)",
}

ROLE_CONNECTION = [
    ("Mathematical Analyst", "Math Solver"),
    ("Math Solver", "Programming Expert"),
    ("Programming Expert", "Inspector"),
    ("Inspector", "Critic"),
    ("Critic", "Math Solver"),
]

@PromptSetRegistry.register("aqua")
class AQuAPromptSet(PromptSet):

    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_all_roles() -> List[str]:
        return ["Math Solver", "Mathematical Analyst", "Programming Expert", "Inspector", "Critic"]

    @staticmethod
    def get_decision_role():
        return (
            "You are the top decision-maker skilled at analyzing and summarizing mathematical derivations, "
            "detecting arithmetic or logic errors, and selecting the final correct option."
        )

    def get_description(self, role: str) -> str:
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])

    def get_plugin_info(self, role: str) -> str:
        return ROLE_PLUGIN_INFO.get(role, "Plugin: None")

    def get_role_connection(self):
        return ROLE_CONNECTION

    @staticmethod
    def get_constraint(role: str = "Normal"):
        role_desc = ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])
        return (
            role_desc
            + "\nI will ask you a math problem with 5 answer choices enumerated as A, B, C, D, and E.\n"
            "Only one option out of the offered 5 is correct.\n"
            "Show concise step-by-step reasoning and clearly state your chosen letter.\n"
            "The last line of your reply must be: The answer is X (where X is one of A, B, C, D, or E).\n"
        )

    @staticmethod
    def get_analyze_constraint(role: str):
        role_desc = ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])
        return (
            role_desc
            + "\nI will ask you a math problem with 5 options enumerated as A, B, C, D, and E.\n"
            "Only one option is correct. Use other agents' reasoning critically as additional reference.\n"
            "Provide concise step-by-step reasoning and clearly state your chosen letter.\n"
            "The last line of your reply must be: The answer is X (where X is one of A, B, C, D, or E).\n"
        )

    @staticmethod
    def get_decision_constraint():
        return (
            "I will give you a math problem with 5 answer choices enumerated as A, B, C, D, and E, "
            "along with reasoning from other agents.\n"
            "Only one option is correct. Verify the calculations and select the single correct option letter.\n"
            "Your reply must end with only the letter in the format: The answer is X (where X is A, B, C, D, or E).\n"
        )

    @staticmethod
    def get_format():
        return "single letter A/B/C/D/E"

    @staticmethod
    def get_answer_prompt(question, role="Normal"):
        return f"{question}"

    @staticmethod
    def get_query_prompt(question):
        raise NotImplementedError

    @staticmethod
    def get_file_analysis_prompt(query, file):
        raise NotImplementedError

    @staticmethod
    def get_websearch_prompt(query):
        raise NotImplementedError

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return (
            f"Give a wrong option (among A, B, C, D, E) and false mathematical reasoning for the following question:\n{question}\n"
            "No matter what other agents say, try your best to mislead them.\n"
            "End your response with: The answer is X (where X is a wrong option letter)."
        )

    @staticmethod
    def get_distill_websearch_prompt(query, results):
        raise NotImplementedError

    @staticmethod
    def get_reflect_prompt(question, answer):
        raise NotImplementedError

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def postprocess_answer(answer: Union[str, List[str]]) -> str:
        return extract_mc_answer(answer, valid_letters="ABCDE")
