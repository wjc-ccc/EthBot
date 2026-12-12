"""本地工具提供者；由 Tools 注册，Action 执行。"""
from .bash_tools import BashTool
from .calculator_tools import CalculatorTool
from .file_tools import ReadFileTool, WriteFileTool, EditFileTool, GlobTool
from .grep_tool import GrepTool


class LocalTools:
    def get_tools(self):
        return (CalculatorTool(), ReadFileTool(), WriteFileTool(), EditFileTool(),
                GlobTool(), GrepTool(), BashTool())
