#!/usr/bin/env python

import json
import logging
import subprocess
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Union

import yaml

logger = logging.getLogger("GDesigner.readers")

class Reader(ABC):
    @abstractmethod
    def parse(self, file_path: Path) -> str:
        pass

class TXTReader(Reader):
    def parse(self, file_path: Path) -> str:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

class PDFReader(Reader):
    def parse(self, file_path: Path) -> str:
        import PyPDF2

        content = PyPDF2.PdfReader(file_path)
        text = ""
        for page_idx in range(len(content.pages)):
            text += f"Page {page_idx + 1}\n" + (content.pages[page_idx].extract_text() or "")
        return text

class DOCXReader(Reader):
    def parse(self, file_path: Path) -> str:
        import docx

        content = docx.Document(str(file_path))
        return "".join(f"Page {i + 1}:\n{para.text}" for i, para in enumerate(content.paragraphs))

class JSONReader(Reader):
    @staticmethod
    def parse_file(file_path: Union[str, Path]) -> list:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def parse(self, file_path: Path) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return str(json.load(f))
        except Exception:
            return ""

class JSONLReader(Reader):
    @staticmethod
    def parse_file(file_path: Union[str, Path]) -> List[dict]:
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def parse(self, file_path: Path) -> str:
        lines = self.parse_file(file_path)
        return "\n".join(str(line) for line in lines)

class YAMLReader(Reader):
    def parse(self, file_path: Path, return_str: bool = True) -> Union[str, Any]:
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return str(data) if return_str else data

class XMLReader(Reader):
    def parse(self, file_path: Path) -> str:
        from bs4 import BeautifulSoup

        with open(file_path, "r", encoding="utf-8") as f:
            return BeautifulSoup(f, "xml").get_text()

class HTMLReader(Reader):
    def parse(self, file_path: Path) -> str:
        from bs4 import BeautifulSoup

        with open(file_path, "r", encoding="utf-8") as f:
            return BeautifulSoup(f, "html.parser").get_text()

class MarkdownReader(Reader):
    def parse(self, file_path: Path) -> str:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

class PythonReader(Reader):
    def parse(self, file_path: Path):
        execution_result = ""
        error = ""
        file_content = ""
        try:
            completed = subprocess.run(["python3", str(file_path)], capture_output=True, text=True, check=True, timeout=15)
            execution_result = "Output:\n" + completed.stdout
        except subprocess.CalledProcessError as e:
            error = "Error:\n" + (e.stderr or "")
        except Exception as e:
            error = f"Error:\n{e}"
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                file_content = "\nFile Content:\n" + f.read()
        except Exception:
            pass
        return file_content, execution_result, error

class ZipReader(Reader):
    def parse(self, file_path: Path) -> str:
        file_content = ""
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            for name in zip_ref.namelist():
                with zip_ref.open(name) as f:
                    file_content += f'File {name}:\n"{f.read().decode("utf-8", errors="replace")}"\n'
        return file_content

READER_MAP = {
    ".zip": ZipReader(),
    ".txt": TXTReader(),
    ".csv": TXTReader(),
    ".pdf": PDFReader(),
    ".docx": DOCXReader(),
    ".json": JSONReader(),
    ".jsonld": JSONReader(),
    ".jsonl": JSONLReader(),
    ".xml": XMLReader(),
    ".yaml": YAMLReader(),
    ".yml": YAMLReader(),
    ".html": HTMLReader(),
    ".htm": HTMLReader(),
    ".xhtml": HTMLReader(),
    ".md": MarkdownReader(),
    ".markdown": MarkdownReader(),
    ".py": PythonReader(),
    ".pdb": TXTReader(),
}

class FileReader:
    def set_reader(self, suffix: str) -> None:
        self.reader = READER_MAP[suffix]

    def read_file(self, file_path: Union[str, Path], task: str = "describe the file") -> str:
        suffix = Path(file_path).suffix.lower()
        self.set_reader(suffix)
        return self.reader.parse(Path(file_path))

class GeneralReader:
    def __init__(self):
        self.file_reader = FileReader()
        self.name = "General File Reader"
        self.description = "A general file reader supporting text, json, jsonl, csv, yaml, python, and document files."

    def read(self, task: str, file: str) -> str:
        file_content = self.file_reader.read_file(file, task)
        suffix = Path(file).suffix.lstrip(".").lower()
        if suffix == "py" and isinstance(file_content, tuple):
            out = f"\nThe {suffix} file contains:\n---\n{file_content[0]}"
            if file_content[1]:
                out += f"\nExecution result:\n{file_content[1]}"
            if file_content[2]:
                out += f"\nExecution error message:\n{file_content[2]}"
            return out + "\n---"
        return f"\nThe {suffix} file contains:\n---\n{file_content}\n---"
