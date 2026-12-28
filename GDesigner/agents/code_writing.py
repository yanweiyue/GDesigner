from typing import Any, Dict, List

from GDesigner.agents.agent_registry import AgentRegistry
from GDesigner.graph.node import Node
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry
from GDesigner.tools.coding.python_executor import (
    PyExecutor,
    extract_python_code,
    has_python_code_block,
)

def extract_doctest_examples(prompt_input: Dict[str, str]) -> List[str]:
    prompt_text = prompt_input.get("task", "")
    lines = [line.strip() for line in prompt_text.split("\n") if line.strip()]
    results: List[str] = []
    lines_iter = iter(lines)
    for line in lines_iter:
        if line.startswith(">>>"):
            function_call = line[3:].strip()
            expected_output = next(lines_iter, None)
            if expected_output and not expected_output.startswith(">>>"):
                results.append(f"assert {function_call} == {expected_output}")
    return results

@AgentRegistry.register("CodeWriting")
class CodeWriting(Node):
    def __init__(self, id: str | None = None, role: str = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "CodeWriting", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_constraint(self.role)
        self.internal_tests: List[str] = []

    def extract_example(self, prompt: Dict[str, str]) -> List[str]:
        return extract_doctest_examples(prompt)

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
        **kwargs,
    ):
        system_prompt = self.constraint
        if self.role == "Fake":
            return system_prompt, self.prompt_set.get_adversarial_answer_prompt(raw_inputs["task"])

        skip_test = self.role in ("Normal Programmer", "Stupid Programmer", "Fake")
        spatial_str = ""
        temporal_str = ""
        executor = PyExecutor()

        for nid, info in spatial_info.items():
            if not skip_test and has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = executor.execute(code, self.internal_tests, timeout=10.0)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                spatial_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                spatial_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"

        for nid, info in temporal_info.items():
            if not skip_test and has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = executor.execute(code, self.internal_tests, timeout=10.0)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                temporal_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                temporal_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"

        user_prompt = f"The task is:\n\n{raw_inputs['task']}\n"
        if spatial_str:
            user_prompt += f"At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        if temporal_str:
            user_prompt += f"In the last round of dialogue, the outputs and feedbacks of some agents were:\n\n{temporal_str}"
        return system_prompt, user_prompt

    async def _async_process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Dict],
        temporal_info: Dict[str, Dict],
    ):
        system_prompt = self.constraint
        if self.role == "Fake":
            return system_prompt, self.prompt_set.get_adversarial_answer_prompt(raw_inputs["task"])

        skip_test = self.role in ("Normal Programmer", "Stupid Programmer", "Fake")
        spatial_str = ""
        temporal_str = ""
        executor = PyExecutor()

        for nid, info in spatial_info.items():
            if not skip_test and has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = await executor.aexecute(code, self.internal_tests, timeout=10.0)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                spatial_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                spatial_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"

        for nid, info in temporal_info.items():
            if not skip_test and has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = await executor.aexecute(code, self.internal_tests, timeout=10.0)
                if is_solved and len(self.internal_tests):
                    return "is_solved", info["output"]
                temporal_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                temporal_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"

        user_prompt = f"The task is:\n\n{raw_inputs['task']}\n"
        if spatial_str:
            user_prompt += f"At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        if temporal_str:
            user_prompt += f"In the last round of dialogue, the outputs and feedbacks of some agents were:\n\n{temporal_str}"
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        self.internal_tests = self.extract_example(input)
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        if system_prompt == "is_solved":
            return user_prompt
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        self.internal_tests = self.extract_example(input)
        system_prompt, user_prompt = await self._async_process_inputs(input, spatial_info, temporal_info)
        if system_prompt == "is_solved":
            return user_prompt
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)
