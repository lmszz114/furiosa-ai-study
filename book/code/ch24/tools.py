from datetime import date, timedelta
from typing import Literal
from langchain_core.tools import tool
from library import open_db

db = open_db()

@tool
def search_library(question: str) -> str:
    """안내문에서 운영 시간, 대출, 시설, 인쇄 요금, 강좌에 관한 내용을 찾는다."""
    docs = db.similarity_search(question, k=3)
    return '\n\n'.join(doc.page_content for doc in docs)

@tool
def add_days(start: str, days: int) -> str:
    """start(YYYY-MM-DD)에서 days일 뒤의 날짜와 요일을 구한다."""
    day = date.fromisoformat(start) + timedelta(days=days)
    return f'{day} {"월화수목금토일"[day.weekday()]}요일'

PERIOD = {'종이책': 14, '전자책': 21}

@tool
def return_date(start: str, item: Literal['종이책', '전자책']) -> str:
    """start(YYYY-MM-DD)에 빌린 자료를 돌려줘야 하는 날짜와 요일을 구한다."""
    return add_days.invoke({'start': start, 'days': PERIOD[item]})
