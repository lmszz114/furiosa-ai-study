#1. Qwen3-8B: 층 36개, K와 V의 머리 8개, 머리마다 숫자 128개
layers, kv_heads, head_dim = 36, 8, 128
per_token = 2 * layers * kv_heads * head_dim * 2   # K와 V 두 벌, 숫자 하나에 2바이트
print(f'토큰 하나 : {per_token / 1000:.0f}KB')

for tokens in [1000, 8000, 40000]:
    print(f'토큰 {tokens:>5}개 : {per_token * tokens / 1e9:5.2f}GB')

#2. 48GB 메모리에 8비트 모델을 올리고 남은 자리
left = 48e9 - 8.2e9
print(f'남은 자리에 담을 수 있는 토큰 : 약 {left / per_token / 10000:.0f}만 개')
for length in [2000, 8000, 32000]:
    print(f'  대화 하나가 {length:>5}토큰이면 {left / per_token / length:4.0f}명')
