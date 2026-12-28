from typing import Literal
from pydantic import BaseModel, Field
from llm import get_llm

Topic = Literal['배송', '가격', '품질', '기타']     # 이 가운데서만 고르게 한다

class Review(BaseModel):
    """상품평을 정리한 결과"""
    feeling: Literal['긍정', '부정', '중립'] = Field(description='글쓴이의 감정')
    topics: list[Topic] = Field(description='언급한 항목', max_length=3)
    stars: int = Field(description='예상 별점', ge=1, le=5)

llm = get_llm().with_structured_output(Review)
reviews = [
    '배송은 하루 만에 왔는데 화면에 줄이 가 있네요. 환불했습니다.',
    '이 가격에 이 정도 소리면 대만족! 선물용으로 하나 더 샀어요.',
    '그냥 평범한 충전기예요.',
]
for text in reviews:
    result = llm.invoke(
        '상품평을 읽고 감정(긍정, 부정, 중립)과 언급한 항목(배송, 가격, 품질, 기타), '
        f'예상 별점(1~5)을 정리해 줘.\n\n상품평: {text}')
    print(result.feeling, result.stars, result.topics)
print(type(result))
