from typing import Any, Dict, List

from GDesigner.agents.agent_registry import AgentRegistry
from GDesigner.agents.code_writing import extract_doctest_examples
from GDesigner.graph.node import Node
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.prompt.prompt_set_registry import PromptSetRegistry
from GDesigner.tools.coding.python_executor import (
    PyExecutor,
    extract_python_code,
    has_python_code_block,
)

@AgentRegistry.register("FinalWriteCode")
class FinalWriteCode(Node):
    def __init__(self, id: str | None = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "FinalWriteCode", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def extract_example(self, prompt: Dict[str, str]) -> List[str]:
        return extract_doctest_examples(prompt)

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        self.role = self.prompt_set.get_decision_role()
        self.constraint = self.prompt_set.get_decision_constraint()
        system_prompt = f"{self.role}.\n {self.constraint}"
        spatial_str = ""
        internal_tests = self.extract_example(raw_inputs)
        executor = PyExecutor()
        for nid, info in spatial_info.items():
            if has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = executor.execute(code, internal_tests, timeout=10.0)
                spatial_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                spatial_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"
        user_prompt = f"The task is:\n\n{raw_inputs['task']}.\n At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        return system_prompt, user_prompt

    async def _async_process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
    ):
        self.role = self.prompt_set.get_decision_role()
        self.constraint = self.prompt_set.get_decision_constraint()
        system_prompt = f"{self.role}.\n {self.constraint}"
        spatial_str = ""
        internal_tests = self.extract_example(raw_inputs)
        executor = PyExecutor()
        for nid, info in spatial_info.items():
            if has_python_code_block(info["output"]):
                code = extract_python_code(info["output"])
                is_solved, feedback, _ = await executor.aexecute(code, internal_tests, timeout=10.0)
                spatial_str += (
                    f"Agent {nid} as a {info['role']}:\n\nThe code written by the agent is:\n\n{info['output']}\n\n"
                    f"Whether it passes internal testing? {is_solved}.\n\nThe feedback is:\n\n{feedback}.\n\n"
                )
            else:
                spatial_str += f"Agent {nid} as a {info['role']} provides the following info: {info['output']}\n\n"
        user_prompt = f"The task is:\n\n{raw_inputs['task']}.\n At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        system_prompt, user_prompt = await self._async_process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)

@AgentRegistry.register("FinalRefer")
class FinalRefer(Node):
    def __init__(self, id: str | None = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "FinalRefer", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _process_inputs(
        self,
        raw_inputs: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        self.role = self.prompt_set.get_decision_role()
        self.constraint = self.prompt_set.get_decision_constraint()
        system_prompt = f"{self.role}.\n {self.constraint}"
        spatial_str = ""
        for nid, info in spatial_info.items():
            spatial_str += f"{nid}: {info['output']}\n\n"
        decision_few_shot = self.prompt_set.get_decision_few_shot()
        user_prompt = (
            f"{decision_few_shot}\nThe task is:\n\n{raw_inputs['task']}.\n"
            f"At the same time, the output of other agents is as follows:\n\n{spatial_str}"
        )
        return system_prompt, user_prompt

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return self.llm.gen(message)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return await self.llm.agen(message)

@AgentRegistry.register("FinalDirect")
class FinalDirect(Node):
    def __init__(self, id: str | None = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "FinalDirect", domain, llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _process_inputs(self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        return None

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        info_list = [info["output"] for info in spatial_info.values()]
        return info_list[-1] if info_list else ""

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        info_list = [info["output"] for info in spatial_info.values()]
        return info_list[-1] if info_list else ""

@AgentRegistry.register("FinalMajorVote")
class FinalMajorVote(Node):
    def __init__(self, id: str | None = None, domain: str = "", llm_name: str = ""):
        super().__init__(id, "FinalMajorVote", domain, llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _process_inputs(self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        return None

    def _vote(self, spatial_info: Dict[str, Any]) -> str:
        counts: Dict[str, int] = {}
        best = ""
        best_count = 0
        for info in spatial_info.values():
            processed = self.prompt_set.postprocess_answer(info["output"])
            counts[processed] = counts.get(processed, 0) + 1
            if counts[processed] > best_count:
                best = processed
                best_count = counts[processed]
        return best

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        return self._vote(spatial_info)

    async def _async_execute(
        self,
        input: Dict[str, str],
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs,
    ):
        return self._vote(spatial_info)
