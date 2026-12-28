from measure import run_once

sentence = 'NPU는 인공지능 계산을 빠르게 처리하는 반도체다. '

print('입력을 늘린다 (출력은 20토큰까지)')
for repeat in [1, 10, 20, 40]:
    r = run_once(sentence * repeat + '위 글을 이어서 써 줘.', max_tokens=20)
    print(f'  입력 {r["in"]:>4}  출력 {r["out"]:>3}  첫 토큰 {r["ttft"]:5.2f}초'
          f'  전체 {r["total"]:5.2f}초')

print('출력을 늘린다 (입력은 그대로)')
for limit in [20, 40, 80, 160]:
    r = run_once(sentence + '위 글을 길게 이어서 써 줘.', max_tokens=limit)
    print(f'  입력 {r["in"]:>4}  출력 {r["out"]:>3}  첫 토큰 {r["ttft"]:5.2f}초'
          f'  전체 {r["total"]:5.2f}초')
