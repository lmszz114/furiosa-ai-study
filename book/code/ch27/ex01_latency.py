import statistics
from measure import run_once

times = []
for i in range(7):
    result = run_once('NPU의 특징을 세 가지 말해 줘.', max_tokens=40)
    times.append(result['total'])
    print(f'{i + 1}회 {result["total"]:.2f}초', end='  ')
print()
print(f'평균 {statistics.mean(times):.2f}초')
print(f'중앙값 {statistics.median(times):.2f}초')
print(f'가장 빠름 {min(times):.2f}초, 가장 느림 {max(times):.2f}초')
