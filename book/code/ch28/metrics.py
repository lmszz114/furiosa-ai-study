import os
import re
import urllib.request

URL = os.getenv('LLM_URL', 'http://127.0.0.1:8000/v1').removesuffix('/v1')

def read_metrics(url=URL + '/metrics'):
    """서버의 지표를 {이름: 값}으로 돌려준다. 라벨만 다른 값은 더한다."""
    with urllib.request.urlopen(url, timeout=5) as response:
        text = response.read().decode('utf-8')
    values = {}
    for line in text.splitlines():
        found = re.match(r'([a-zA-Z_:][\w:]*)(\{.*\})?\s+(\S+)$', line)
        if found:                                  # #으로 시작하는 설명은 걸러진다
            name = found[1]
            values[name] = values.get(name, 0) + float(found[3])
    return values

if __name__ == '__main__':
    for name, value in read_metrics().items():
        print(name, value)
