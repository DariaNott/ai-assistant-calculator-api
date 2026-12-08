from pydantic import BaseModel, ConfigDict, Field


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddArguments(ToolArguments):
    a: float
    b: float


class SubtractArguments(ToolArguments):
    a: float
    b: float


class MultiplyArguments(ToolArguments):
    a: float
    b: float


class DivideArguments(ToolArguments):
    a: float
    b: float


class PercentageArguments(ToolArguments):
    value: float
    percent: float


tool_schemas = {
    "add": AddArguments,
    "subtract": SubtractArguments,
    "multiply": MultiplyArguments,
    "divide": DivideArguments,
    "percentage": PercentageArguments,
}