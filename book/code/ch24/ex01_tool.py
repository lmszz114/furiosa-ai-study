from langchain_core.tools import tool
from llm import get_llm

@tool
def multiply(a: int, b: int) -> int:
    """두 정수를 곱한다."""
    return a * b

print(multiply.name, '/', multiply.description, '/', multiply.args)

question = '748213 곱하기 90817은 얼마야? 숫자만 답해.'
print('혼자 계산 :', get_llm().invoke(question).content)

response = get_llm().bind_tools([multiply]).invoke(question)
print('도구 요청 :', response.tool_calls)
for call in response.tool_calls:                   # 실행은 우리 코드가 한다
    print('도구 실행 :', multiply.invoke(call['args']))
