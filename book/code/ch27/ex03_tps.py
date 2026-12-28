from measure import run_once

limit = 200
for prompt in ['NPU를 한 문장으로 설명해 줘.', 'NPU의 역사를 아주 자세히 설명해 줘.']:
    r = run_once(prompt, max_tokens=limit)
    print(prompt)
    print(f'  실제 출력 {r["out"]}토큰, 전체 {r["total"]:.2f}초, '
          f'첫 토큰 {r["ttft"]:.2f}초')
    print(f'  상한으로 계산   {limit / r["total"]:6.2f} TPS')
    print(f'  실제 토큰으로   {r["tps"]:6.2f} TPS')
    print(f'  첫 토큰 뒤부터  {r["decode_tps"]:6.2f} TPS')
